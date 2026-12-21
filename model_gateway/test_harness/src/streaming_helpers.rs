pub fn create_realistic_chunks(input: &str) -> Vec<String> {
    let mut chunks = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        let chunk_size = if i + 3 <= chars.len() && chars[i].is_ascii_alphanumeric() {
            3 // Longer chunks for alphanumeric sequences
        } else {
            2 // Shorter chunks for special characters
        };

        let end = (i + chunk_size).min(chars.len());
        let chunk: String = chars[i..end].iter().collect();
        chunks.push(chunk);
        i = end;
    }

    chunks
}

pub fn create_strategic_chunks(input: &str) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = input.chars().collect();

    for (i, &ch) in chars.iter().enumerate() {
        current.push(ch);

        let should_break = matches!(ch, '"' | ':' | ',' | '{' | '}' | '[' | ']')
            || (i > 0 && chars[i-1] == '"' && ch == ' ') // Space after quote
            || current.len() >= 5; // Max 5 chars per chunk

        if should_break && !current.is_empty() {
            chunks.push(current.clone());
            current.clear();
        }
    }

    if !current.is_empty() {
        chunks.push(current);
    }

    chunks
}

pub fn create_bug_scenario_chunks() -> Vec<&'static str> {
    vec![
        "{",
        "\"",
        "name",
        "\"",
        ":",
        " ",
        "\"",     // Bug occurs here: parser has {"name": "
        "search", // Use valid tool name
        "\"",
        ",",
        " ",
        "\"",
        "arguments",
        "\"",
        ":",
        " ",
        "{",
        "\"",
        "query",
        "\"",
        ":",
        " ",
        "\"",
        "test query",
        "\"",
        "}",
        "}",
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_realistic_chunks() {
        let input = r#"{"name": "test"}"#;
        let chunks = create_realistic_chunks(input);

        assert!(chunks.len() > 3);

        let reconstructed: String = chunks.join("");
        assert_eq!(reconstructed, input);
    }

    #[test]
    fn test_strategic_chunks_breaks_after_quotes() {
        let input = r#"{"name": "value"}"#;
        let chunks = create_strategic_chunks(input);

        assert!(chunks.iter().any(|c| c.ends_with('"')));
        assert!(chunks.iter().any(|c| c.ends_with(':')));

        let reconstructed: String = chunks.join("");
        assert_eq!(reconstructed, input);
    }

    #[test]
    fn test_bug_scenario_chunks() {
        let chunks = create_bug_scenario_chunks();
        let reconstructed: String = chunks.join("");

        assert!(reconstructed.contains(r#"{"name": "search""#));

        let joined = chunks.join("|");
        assert!(joined.contains(" |\"")); // The bug happens at {"name": " and then "
    }
}
