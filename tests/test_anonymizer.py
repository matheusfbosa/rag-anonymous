from rag_anonymous.anonymizer import (
    DEFAULT_ENTITIES,
    Anonymizer,
    _ensure_str,
    _entities_from_env,
    strip_markdown_emphasis,
)


class TestEnsureStr:
    def test_none_becomes_empty_string(self):
        assert _ensure_str(None) == ""

    def test_plain_string_returned_as_str(self):
        result = _ensure_str("hello")
        assert result == "hello"
        assert type(result) is str

    def test_list_joined_with_spaces(self):
        assert _ensure_str(["foo", "bar", "baz"]) == "foo bar baz"

    def test_tuple_joined_with_spaces(self):
        assert _ensure_str(("foo", "bar")) == "foo bar"

    def test_nested_iterables_are_flattened(self):
        assert _ensure_str(["a", ["b", "c"]]) == "a b c"

    def test_arbitrary_object_falls_back_to_str(self):
        assert _ensure_str(42) == "42"

        class Custom:
            def __str__(self) -> str:
                return "custom-repr"

        assert _ensure_str(Custom()) == "custom-repr"


class TestEntitiesFromEnv:
    def test_default_when_env_unset(self, monkeypatch):
        monkeypatch.delenv("RAG_ANON_ANONYMIZER_ENTITIES", raising=False)
        assert _entities_from_env() == DEFAULT_ENTITIES.split(",")

    def test_custom_value_is_split_on_commas(self, monkeypatch):
        monkeypatch.setenv("RAG_ANON_ANONYMIZER_ENTITIES", "PERSON,EMAIL_ADDRESS")
        assert _entities_from_env() == ["PERSON", "EMAIL_ADDRESS"]

    def test_single_entity(self, monkeypatch):
        monkeypatch.setenv("RAG_ANON_ANONYMIZER_ENTITIES", "PERSON")
        assert _entities_from_env() == ["PERSON"]


class TestStripMarkdownEmphasis:
    def test_bold_removed(self):
        assert strip_markdown_emphasis("by **Mr B. Hussain**, a lawyer") == (
            "by Mr B. Hussain, a lawyer"
        )

    def test_italic_and_code_removed(self):
        assert (
            strip_markdown_emphasis("*Ms Kruse* and `__Mr X__`") == "Ms Kruse and Mr X"
        )

    def test_placeholder_kept(self):
        assert strip_markdown_emphasis("**<PERSON>**") == "<PERSON>"


class TestAnonymizeAnswer:
    def test_strips_markdown_before_anonymizing(self, monkeypatch):
        seen: list[str] = []
        anonymizer = object.__new__(Anonymizer)
        monkeypatch.setattr(
            anonymizer, "anonymize", lambda text: seen.append(text) or text
        )

        assert anonymizer.anonymize_answer("**Mr X**") == "Mr X"
        assert seen == ["Mr X"]
