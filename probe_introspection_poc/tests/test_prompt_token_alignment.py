from src.render_prompts import find_statement_last_token, validate_prompt_families


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        result = {"input_ids": self.encode(text)}
        if return_offsets_mapping:
            result["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return result


def test_statement_alignment_uses_final_verbatim_statement():
    tokenizer = CharacterTokenizer()
    statement = "Paris is in France."
    rendered = f"system mentions {statement}\nuser\nStatement: {statement}\nassistant\n"
    ids = tokenizer.encode(rendered)
    index = find_statement_last_token(tokenizer, rendered, statement, ids)
    assert rendered[index] == "."
    assert index == rendered.rfind(statement) + len(statement) - 1


def test_introspection_control_length_tolerance_is_enforced():
    tokenizer = CharacterTokenizer()
    prompts = {
        "neutral": ["n"] * 5,
        "deliberate": ["d"] * 5,
        "introspect": ["same"] * 5,
        "length_control": ["same!"] * 5,
    }
    counts = validate_prompt_families(tokenizer, prompts, tolerance=2)
    assert all(row["difference"] == -1 for row in counts)

