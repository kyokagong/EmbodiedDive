use std::path::PathBuf;

use serde_json::{json, Value};

use video_agent_gateway::tool_parser::{
    parse_and_validate_tool_call, ToolParseError, ToolRegistry, ToolSyntax,
};

fn load_registry() -> ToolRegistry {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("contracts/schemas/robot-tools.v1.json");
    let raw = std::fs::read_to_string(&path).expect("failed to read robot-tools.v1.json");
    let tools: Vec<Value> = serde_json::from_str(&raw).expect("failed to parse tools JSON");
    assert_eq!(tools.len(), 20);
    ToolRegistry::from_tool_values(&tools)
}

#[test]
fn parses_json_tag_syntax_with_think_prefix() {
    let reg = load_registry();
    let raw = r#"<think>checking coffee table</think>
<tool_call>
{"name": "navigate_to", "arguments": {"target": "kitchen_counter", "speed": "slow"}}
</tool_call>"#;
    let parsed = parse_and_validate_tool_call(raw, &reg).unwrap();
    assert_eq!(parsed.syntax, ToolSyntax::JsonTag);
    assert_eq!(parsed.name, "navigate_to");
    assert_eq!(
        parsed.arguments,
        json!({"target": "kitchen_counter", "speed": "slow"})
    );
}

#[test]
fn parses_xml_function_syntax_with_typed_params() {
    let reg = load_registry();
    let raw = r#"<tool_call>
<function=detect_objects>
<parameter=labels>
["blue cup", "red mug"]
</parameter>
</function>
</tool_call>"#;
    let parsed = parse_and_validate_tool_call(raw, &reg).unwrap();
    assert_eq!(parsed.syntax, ToolSyntax::XmlFunction);
    assert_eq!(parsed.name, "detect_objects");
    assert_eq!(parsed.arguments, json!({"labels": ["blue cup", "red mug"]}));
}

#[test]
fn parses_pythonic_syntax_with_literals() {
    let reg = load_registry();
    let raw = "detect_objects(labels=['blue cup', 'ceramic mug'])";
    let parsed = parse_and_validate_tool_call(raw, &reg).unwrap();
    assert_eq!(parsed.syntax, ToolSyntax::Pythonic);
    assert_eq!(parsed.name, "detect_objects");
    assert_eq!(
        parsed.arguments,
        json!({"labels": ["blue cup", "ceramic mug"]})
    );

    let raw2 = "move_relative(forward_m=0.45, lateral_m=-0.1, yaw_deg=15)";
    let parsed2 = parse_and_validate_tool_call(raw2, &reg).unwrap();
    assert_eq!(parsed2.syntax, ToolSyntax::Pythonic);
    assert_eq!(parsed2.name, "move_relative");
    assert_eq!(
        parsed2.arguments,
        json!({"forward_m": 0.45, "lateral_m": -0.1, "yaw_deg": 15})
    );

    let raw3 = "get_robot_pose()";
    let parsed3 = parse_and_validate_tool_call(raw3, &reg).unwrap();
    assert_eq!(parsed3.syntax, ToolSyntax::Pythonic);
    assert_eq!(parsed3.name, "get_robot_pose");
    assert_eq!(parsed3.arguments, json!({}));

    let raw4 = r#"navigate_to("kitchen_counter", speed="slow")"#;
    let parsed4 = parse_and_validate_tool_call(raw4, &reg).unwrap();
    assert_eq!(parsed4.syntax, ToolSyntax::Pythonic);
    assert_eq!(parsed4.name, "navigate_to");
    assert_eq!(
        parsed4.arguments,
        json!({"target": "kitchen_counter", "speed": "slow"})
    );
}

#[test]
fn rejects_missing_required_param_and_unknown_tool() {
    let reg = load_registry();
    let err = parse_and_validate_tool_call(
        "<tool_call>{\"name\": \"pick_object\", \"arguments\": {\"object_id\": \"cup_01\"}}</tool_call>",
        &reg,
    )
    .unwrap_err();
    assert_eq!(
        err,
        ToolParseError::MissingRequiredParam {
            tool: "pick_object".to_string(),
            param: "grasp_mode".to_string(),
        }
    );

    let err2 = parse_and_validate_tool_call(
        "<tool_call>{\"name\": \"self_destruct\", \"arguments\": {}}</tool_call>",
        &reg,
    )
    .unwrap_err();
    assert_eq!(err2, ToolParseError::UnknownTool("self_destruct".to_string()));
}

#[test]
fn rejects_pythonic_code_injection_and_truncated_xml() {
    let reg = load_registry();
    // Arbitrary identifier / function call inside arguments must be rejected
    let err = parse_and_validate_tool_call(
        "navigate_to(target=__import__('os').system('id'))",
        &reg,
    )
    .unwrap_err();
    assert!(matches!(err, ToolParseError::Malformed(_)));

    // Truncated XML missing </function>
    let err2 = parse_and_validate_tool_call(
        "<tool_call>\n<function=pick_object>\n<parameter=object_id>\nblue_cup",
        &reg,
    )
    .unwrap_err();
    assert!(matches!(err2, ToolParseError::Malformed(_)));
}
