pub(super) const MIDDLEWARE_EXPORTS_WAT: &str = r#"
            (component $types
                (type $header (record (field "name" string) (field "value" string)))
                (export $header_named "header" (type $header))
                (type $request (record
                    (field "method" string)
                    (field "path" string)
                    (field "query" string)
                    (field "headers" (list $header_named))
                    (field "body" (list u8))
                    (field "request-id" string)
                    (field "now-epoch-ms" u64)))
                (export "request" (type $request))
                (type $response (record
                    (field "status" u16)
                    (field "headers" (list $header_named))
                    (field "body" (list u8))))
                (export "response" (type $response))
                (type $modify_action (record
                    (field "status" (option u16))
                    (field "headers-set" (list $header_named))
                    (field "headers-add" (list $header_named))
                    (field "headers-remove" (list string))
                    (field "body-replace" (option (list u8)))))
                (export $modify_action_named "modify-action" (type $modify_action))
                (type $action (variant
                    (case "continue")
                    (case "reject" u16)
                    (case "modify" $modify_action_named)))
                (export "action" (type $action)))
            (instance $types_instance (instantiate $types))
            (export $shared "smg:gateway/middleware-types" (instance $types_instance))
            (alias export $shared "request" (type $request))
            (alias export $shared "response" (type $response))
            (alias export $shared "action" (type $action))

            (type $on_request_type (func (param "req" $request) (result $action)))
            (func $on_request (type $on_request_type)
                (canon lift (core func $instance "on-request")
                    (memory (core memory $instance "memory"))
                    (realloc (core func $instance "cabi_realloc"))))
            (instance $on_request_instance (export "on-request" (func $on_request)))
            (export "smg:gateway/middleware-on-request" (instance $on_request_instance))

            (type $on_response_type (func (param "resp" $response) (result $action)))
            (func $on_response (type $on_response_type)
                (canon lift (core func $instance "on-response")
                    (memory (core memory $instance "memory"))
                    (realloc (core func $instance "cabi_realloc"))))
            (instance $on_response_instance (export "on-response" (func $on_response)))
            (export "smg:gateway/middleware-on-response" (instance $on_response_instance)))
"#;

/// The first kibibyte is reserved for hook results: returning address zero without
/// writing there yields `Action::Continue`.
pub(super) fn middleware_component(
    start_body: &str,
    on_request_body: &str,
    on_response_body: &str,
) -> Vec<u8> {
    format!(
        r#"
        (component
            (core module $guest
                (memory (export "memory") 1)
                (global $next (mut i32) (i32.const 1024))
                (func $spin
                    (local $n i64)
                    (local.set $n (i64.const 5000000000))
                    (loop $again
                        (i32.store (i32.const 512) (i32.wrap_i64 (local.get $n)))
                        (br_if $again
                            (i64.gt_u
                                (local.tee $n (i64.sub (local.get $n) (i64.const 1)))
                                (i64.const 0)))))
                (func $start
                    {start_body})
                (start $start)
                (func (export "cabi_realloc")
                    (param i32 i32) (param $align i32) (param $size i32) (result i32)
                    (local $at i32)
                    (local.set $at
                        (i32.and
                            (i32.add (global.get $next) (i32.sub (local.get $align) (i32.const 1)))
                            (i32.sub (i32.const 0) (local.get $align))))
                    (global.set $next (i32.add (local.get $at) (local.get $size)))
                    (local.get $at))
                (func (export "on-request")
                    (param i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i64) (result i32)
                    {on_request_body})
                (func (export "on-response")
                    (param i32 i32 i32 i32 i32) (result i32)
                    {on_response_body}))
            (core instance $instance (instantiate $guest))
{MIDDLEWARE_EXPORTS_WAT}
        "#
    )
    .into_bytes()
}
