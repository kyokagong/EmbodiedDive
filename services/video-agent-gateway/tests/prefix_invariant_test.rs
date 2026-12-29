use std::path::PathBuf;

use serde_json::{json, Value};

use video_agent_gateway::config::EpochConfig;
use video_agent_gateway::protocol::{ResolutionProfile, VideoFrameHeader, FRAME_VERSION_V1};
use video_agent_gateway::qwen4_codec::{Qwen4Codec, ReasoningEffort};
use video_agent_gateway::session_state::SessionState;
use video_agent_gateway::video_ingest::StoredFrame;

fn load_real_codec() -> Qwen4Codec {
    let model_dir = std::env::var("QWEN4_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/data/kk/models/Qwen/Qwen4-35B-A3B-FP8"));
    Qwen4Codec::load(
        &model_dir.join("tiktoken.model"),
        &model_dir.join("tokenizer_config.json"),
    )
    .expect("failed to load real Qwen4 codec")
}

fn load_tools() -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("contracts/schemas/robot-tools.v1.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn fake_frame(epoch_id: u32, seq: u64) -> StoredFrame {
    StoredFrame {
        path: PathBuf::from(format!("/dev/shm/embodied_dive/test/e{epoch_id:03}_f{seq:06}.jpg")),
        bytes: 18_000,
        header: VideoFrameHeader {
            version: FRAME_VERSION_V1,
            profile: ResolutionProfile::Default,
            cam_id: 0,
            ts_ms: seq * 250,
            pose_x: seq as f32 * 0.1,
            pose_y: 0.0,
            pose_yaw: 0.0,
            flags: 0,
        },
        epoch_id,
        seq,
    }
}

#[test]
fn warm_input_ids_is_strict_prefix_across_multi_step_and_epoch_rollover() {
    let codec = load_real_codec();
    let tools = load_tools();
    let mut state = SessionState::new(
        "sess_prefix_01".to_string(),
        "robot-01".to_string(),
        "找到茶几上的蓝色水杯并放到厨房操作台。".to_string(),
        "你是一个具身家庭服务机器人的实时视觉决策大脑。".to_string(),
        tools,
        false,
        ResolutionProfile::Default,
        ReasoningEffort::Off,
    );

    let mut prev_decision_len = 0usize;

    for step in 1..=6u32 {
        // Stage A: Warm with micro-batch frame 1 during robot motion
        let f_warm = fake_frame(state.epoch_id, state.next_frame_seq());
        state.append_warm_frames(&[f_warm]);
        let (warm_ids, warm_imgs) = state
            .build_warm_request(&codec, ReasoningEffort::Off)
            .expect("build_warm_request failed");
        assert!(!warm_ids.is_empty());
        assert!(!warm_imgs.is_empty());
        state.mark_warm_completed(warm_ids.clone(), ReasoningEffort::Off, 240.0);

        // Stage B: Append tail frame + telemetry and generate decision_input_ids
        let f_tail = fake_frame(state.epoch_id, state.next_frame_seq());
        let telemetry = json!({"pose": [step as f64 * 0.5, 0.1, 0.0], "holding": null});
        let (decision_ids, dec_imgs) = state
            .prepare_decision_request(
                &codec,
                ReasoningEffort::Off,
                &[f_tail],
                Some(&telemetry),
                None,
            )
            .expect("prepare_decision_request must satisfy strict prefix invariant");

        assert!(
            decision_ids.starts_with(&warm_ids),
            "Step {step}: decision_ids MUST strictly extend warm_ids"
        );
        assert!(decision_ids.len() > warm_ids.len());
        assert_eq!(dec_imgs.len(), warm_imgs.len() + 1);
        assert!(decision_ids.len() > prev_decision_len);
        prev_decision_len = decision_ids.len();

        let call_id = format!("call_{step:02}");
        state.commit_tool_call(&call_id, "detect_objects", &json!({"labels": ["blue cup"]}));
        state.commit_tool_result(&call_id, true, &json!({"found": true}));
    }

    // Trigger Epoch Rollover and verify fresh Epoch also preserves warm -> decision prefix invariant
    let low_cfg = EpochConfig {
        token_watermark: 100_000,
        step_watermark: 6,
        frame_watermark: 100,
    };
    assert!(state.needs_epoch_rollover(&low_cfg));
    let (old_ep, new_ep, old_paths) = state.apply_epoch_rollover("已完成客厅定位与抓取，准备前往厨房。");
    assert_eq!(old_ep, 1);
    assert_eq!(new_ep, 2);
    assert!(!state.needs_epoch_rollover(&low_cfg));
    // 12 frames created in epoch 1; latest 1 carried over -> 11 old frames returned for cleanup
    assert_eq!(old_paths.len(), 11);

    let f_new_warm = fake_frame(state.epoch_id, state.next_frame_seq());
    state.append_warm_frames(&[f_new_warm]);
    let (warm2, _) = state
        .build_warm_request(&codec, ReasoningEffort::Off)
        .unwrap();
    state.mark_warm_completed(warm2.clone(), ReasoningEffort::Off, 210.0);

    let (dec2, _) = state
        .prepare_decision_request(
            &codec,
            ReasoningEffort::Off,
            &[],
            Some(&json!({"pose": [3.0, -0.5, 0.0]})),
            Some("改放到餐桌上"),
        )
        .unwrap();
    assert!(dec2.starts_with(&warm2));
}
