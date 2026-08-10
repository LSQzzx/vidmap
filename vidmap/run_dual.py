"""End-to-end synchronized dual-fisheye reconstruction entrypoint."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

logger = logging.getLogger("vidmap.cli.run_dual")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "--input_data",
        required=True,
        help="Directory containing synchronized front.mp4 and back.mp4.",
    )
    parser.add_argument("--output", required=True, help="Dual-fisheye run directory.")
    parser.add_argument("--frontend-conf", default="calib/base")
    parser.add_argument("--mapping-conf", default="calib/base")
    parser.add_argument("--fisheye-fov-deg", type=float, default=200.0)
    parser.add_argument("--keyframe-reference", choices=("front", "back"), default="front")
    parser.add_argument("--name", type=str)
    parser.add_argument("--force-frontend", action="store_true")
    parser.add_argument("-o", "--overwrite", action="store_true")
    from vidmap.run_options import add_run_arguments

    add_run_arguments(parser, mapping=True)
    return parser


def _run_mapping(frontend_conf, mapping_conf, frontend_result, output, run_options, *, label, overwrite):
    from vidmap.reconstruction import run_mapping

    reconstruction = run_mapping(
        mapping_conf,
        frontend_conf=frontend_conf,
        mapper_inputs=frontend_result.mapper_inputs,
        output_dir=output,
        scene_name=label,
        run_options=run_options,
        overwrite_outputs=overwrite,
    )
    reconstruction_dir = Path(output) / "rec"
    reconstruction_dir.mkdir(parents=True, exist_ok=True)
    reconstruction.write(reconstruction_dir)
    return reconstruction


def _camera_report(reconstruction):
    return {
        str(camera_id): {
            "model": camera.model.name,
            "width": int(camera.width),
            "height": int(camera.height),
            "params": list(map(float, camera.params)),
        }
        for camera_id, camera in reconstruction.cameras.items()
    }


def main(argv=None) -> int:
    try:
        from vidmap.configuration.build import parse_config_args, split_stage_overrides

        parser = build_parser()
        args, override_tokens = parse_config_args(parser, argv)
        try:
            frontend_overrides, mapping_overrides = split_stage_overrides(override_tokens)
        except ValueError as error:
            parser.error(str(error).replace("Pipeline config", "Dual-fisheye config"))

        from vidmap.configuration.build import build_frontend_config, build_mapping_config
        from vidmap.configuration.names import FRONTEND_CONFIG_DIR, MAPPING_CONFIG_DIR, resolve_config_path

        frontend_conf = build_frontend_config(
            resolve_config_path(args.frontend_conf, FRONTEND_CONFIG_DIR),
            source_name=args.frontend_conf,
            override_tokens=frontend_overrides,
        )
        mapping_conf = build_mapping_config(
            resolve_config_path(args.mapping_conf, MAPPING_CONFIG_DIR),
            source_name=args.mapping_conf,
            name=args.name,
            override_tokens=mapping_overrides,
        )
        if frontend_conf.pipeline.use_geocalib or frontend_conf.pipeline.view_graph_calibration:
            parser.error("Raw fisheye input requires a calibrated frontend config with GeoCalib and VGC disabled")

        from vidmap.run_options import RunOptions
        from vidmap.utils.logging import configure_logging

        run_options = RunOptions.from_namespace(args)
        configure_logging(run_options.verbosity)

        input_dir = Path(args.input_data).expanduser().resolve()
        if not input_dir.is_dir():
            parser.error(f"--input_data is not a directory: {input_dir}")
        videos = {label: input_dir / f"{label}.mp4" for label in ("front", "back")}
        for label, path in videos.items():
            if not path.is_file():
                parser.error(f"Missing {label} video: {path}")
        output = Path(args.output).expanduser().resolve()
        report_path = output / "dual_fisheye.json"
        if report_path.exists() and not args.overwrite:
            parser.error(f"Completed output already exists; choose a new directory or pass --overwrite: {report_path}")
        output.mkdir(parents=True, exist_ok=True)

        from vidmap.mapper.runtime import load_mapping_runtime

        load_mapping_runtime()

        from vidmap.dual_fisheye import (
            estimate_trajectory_alignment,
            final_back_from_front,
            mapper_keyframe_names,
            merge_rig_reconstructions,
            rigid3d_dict,
            run_rig_bundle_adjustment,
            validate_decoded_pair,
            validate_video_pair,
            write_nominal_fisheye_intrinsics,
        )
        from vidmap.frontend.runner import run_local_frontend
        from vidmap.reconstruction import decode_video_frames

        video_metadata = validate_video_pair(videos["front"], videos["back"])
        stream_roots = {label: output / label for label in ("front", "back")}
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = {
                label: pool.submit(decode_video_frames, videos[label], stream_roots[label], max_image_size=1200)
                for label in ("front", "back")
            }
            image_dirs = {label: task.result() for label, task in pending.items()}
        decoded_names = validate_decoded_pair(image_dirs["front"], image_dirs["back"])
        intrinsics = {
            label: write_nominal_fisheye_intrinsics(
                image_dirs[label],
                stream_roots[label] / "nominal_intrinsics.yaml",
                fov_deg=args.fisheye_fov_deg,
            )
            for label in ("front", "back")
        }

        reference = args.keyframe_reference
        follower = "back" if reference == "front" else "front"
        frontends = {}
        logger.info("Running adaptive keyframe reference stream: %s", reference)
        frontends[reference] = run_local_frontend(
            frontend_conf,
            image_dirs[reference],
            workspace=stream_roots[reference],
            intrinsics_path=intrinsics[reference],
            force_frontend=args.force_frontend,
        )
        keyframe_names = mapper_keyframe_names(frontends[reference].mapper_inputs.database_path)
        logger.info("Running synchronized follower stream %s with %d fixed keyframes", follower, len(keyframe_names))
        frontends[follower] = run_local_frontend(
            frontend_conf,
            image_dirs[follower],
            workspace=stream_roots[follower],
            imnames=keyframe_names,
            intrinsics_path=intrinsics[follower],
            force_frontend=args.force_frontend,
            force_all_keyframes=True,
        )
        follower_names = mapper_keyframe_names(frontends[follower].mapper_inputs.database_path)
        if follower_names != keyframe_names:
            raise RuntimeError("Follower frontend did not preserve the reference keyframe schedule")

        reconstructions = {
            label: _run_mapping(
                frontend_conf,
                mapping_conf,
                frontends[label],
                stream_roots[label],
                run_options,
                label=label,
                overwrite=args.overwrite,
            )
            for label in ("front", "back")
        }

        alignment = estimate_trajectory_alignment(reconstructions["front"], reconstructions["back"])
        merged, merge_stats = merge_rig_reconstructions(
            reconstructions["front"],
            reconstructions["back"],
            alignment,
        )
        rec_init = output / "rec_init"
        rec_init.mkdir(parents=True, exist_ok=True)
        merged.write(rec_init)
        initial_extrinsic = rigid3d_dict(final_back_from_front(merged))
        initial_cameras = _camera_report(merged)

        ba_stats = run_rig_bundle_adjustment(merged)
        final_extrinsic = rigid3d_dict(final_back_from_front(merged))
        final_cameras = _camera_report(merged)
        rec_dir = output / "rec"
        rec_dir.mkdir(parents=True, exist_ok=True)
        merged.write(rec_dir)

        report = {
            "schema_version": 1,
            "input": {
                "directory": str(input_dir),
                "videos": {label: str(path) for label, path in videos.items()},
                "metadata": video_metadata,
                "decoded_frame_count": len(decoded_names),
                "decoded_first_frame": decoded_names[0],
                "decoded_last_frame": decoded_names[-1],
                "decode_max_image_size": 1200,
            },
            "fisheye_fov_deg": args.fisheye_fov_deg,
            "keyframe_reference": reference,
            "keyframe_count": len(keyframe_names),
            "alignment": alignment.as_dict(),
            "merge": merge_stats,
            "initial_back_from_front": initial_extrinsic,
            "final_back_from_front": final_extrinsic,
            "initial_cameras": initial_cameras,
            "final_cameras": final_cameras,
            "bundle_adjustment": ba_stats,
        }
        temporary_report = report_path.with_suffix(".json.tmp")
        temporary_report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary_report.replace(report_path)
        logger.info("Dual-fisheye reconstruction written to %s", rec_dir)
        logger.info("Dual-fisheye report written to %s", report_path)
        return 0
    except KeyboardInterrupt:
        logger.warning("Received keyboard interrupt; exiting")
        return 1
    except SystemExit:
        raise
    except Exception as error:
        logger.exception("Dual-fisheye reconstruction failed: %s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
