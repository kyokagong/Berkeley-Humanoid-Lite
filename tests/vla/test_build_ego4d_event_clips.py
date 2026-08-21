from scripts.vla.build_ego4d_event_clips import build_selection


def test_build_selection_uses_clip_relative_action_times_and_action_uids():
    document = {
        "videos": [
            {
                "video_uid": "video-1",
                "annotated_intervals": [
                    {
                        "clip_uid": "clip-1",
                        "narrated_actions": [
                            {
                                "uid": "action-1",
                                "narration_annotation_uid": "shared-narration",
                                "clip_start_sec": 1.25,
                                "clip_end_sec": 2.5,
                            },
                            {
                                "uid": "action-2",
                                "narration_annotation_uid": "shared-narration",
                                "clip_start_sec": 4.0,
                                "clip_end_sec": 6.25,
                            },
                        ],
                    }
                ],
            }
        ]
    }
    scenarios = [
        {
            "scenario_id": "reach_cube_a",
            "task_family": "reach",
            "provenance": {"source_event_ids": ["ego4d:video-1:action-1"]},
        },
        {
            "scenario_id": "push_cube_b",
            "task_family": "push",
            "provenance": {"source_event_ids": ["ego4d:video-1:action-2"]},
        },
    ]

    assert build_selection(document, scenarios) == [
        {
            "event_id": "ego4d:video-1:action-2",
            "scenario_id": "push_cube_b",
            "task_family": "push",
            "video_uid": "video-1",
            "clip_uid": "clip-1",
            "clip_start_s": 4.0,
            "clip_end_s": 6.25,
            "duration_s": 2.25,
            "output_file": "clips/push_cube_b.mp4",
        },
        {
            "event_id": "ego4d:video-1:action-1",
            "scenario_id": "reach_cube_a",
            "task_family": "reach",
            "video_uid": "video-1",
            "clip_uid": "clip-1",
            "clip_start_s": 1.25,
            "clip_end_s": 2.5,
            "duration_s": 1.25,
            "output_file": "clips/reach_cube_a.mp4",
        },
    ]
