import json

import pytest

from cognitive_vln.model_worker import sentence_settings


def test_plain_encoder_has_no_prompt(tmp_path):
    assert sentence_settings(tmp_path) == ("mean_tokens", "")


def test_last_token_with_default_document_prompt(tmp_path):
    folder = tmp_path / "1_Pooling"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({
        "pooling_mode_mean_tokens": False, "pooling_mode_lasttoken": True, "include_prompt": True}))
    (tmp_path / "config_sentence_transformers.json").write_text(json.dumps({
        "prompts": {"query": "", "document": "Document: "}, "default_prompt_name": "document"}))
    assert sentence_settings(tmp_path) == ("lasttoken", "Document: ")


def test_decline_concatenated_sentence_pooling(tmp_path):
    folder = tmp_path / "1_Pooling"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({
        "pooling_mode_mean_tokens": True, "pooling_mode_lasttoken": True}))
    with pytest.raises(ValueError, match="pooling modes"):
        sentence_settings(tmp_path)
