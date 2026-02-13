import pytest
from llm_cerebras.cerebras import CerebrasModel
from unittest.mock import patch, MagicMock

@pytest.fixture
def cerebras_model():
    return CerebrasModel("cerebras-llama3.1-8b")  # Use the full model ID with prefix

def test_cerebras_model_initialization(cerebras_model):
    assert cerebras_model.model_id == "cerebras-llama3.1-8b"
    assert cerebras_model.can_stream == True
    assert cerebras_model.api_base == "https://api.cerebras.ai/v1"

def test_build_messages(cerebras_model):
    prompt = MagicMock()
    prompt.prompt = "Test prompt"
    conversation = None
    messages = cerebras_model._build_messages(prompt, conversation)
    assert len(messages) == 1
    assert messages[0] == {"role": "user", "content": "Test prompt"}

@patch('llm_cerebras.cerebras.httpx.post')
@patch('llm_cerebras.cerebras.llm.get_key')
def test_execute_non_streaming(mock_get_key, mock_post, cerebras_model):
    mock_get_key.return_value = "fake-api-key"
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "Test response"}}]
    }
    mock_post.return_value = mock_response

    prompt = MagicMock()
    prompt.prompt = "Test prompt"
    prompt.options.temperature = 0.7
    prompt.options.max_tokens = None
    prompt.options.top_p = 1
    prompt.options.seed = None
    prompt.options.reasoning_effort = None
    prompt.options.disable_reasoning = None
    
    # Make sure prompt doesn't have a schema attribute
    type(prompt).schema = None

    response = MagicMock()
    conversation = None

    result = list(cerebras_model.execute(prompt, False, response, conversation))

    assert result == ["Test response"]
    mock_post.assert_called_once()

@pytest.fixture
def gpt_oss_model():
    model = CerebrasModel("cerebras-gpt-oss-120b")
    return model


@pytest.fixture
def zai_glm_model():
    model = CerebrasModel("cerebras-zai-glm-4.7")
    return model


def _make_prompt(**option_overrides) -> MagicMock:
    """Create a mock prompt with default options, applying any overrides."""
    prompt = MagicMock()
    prompt.prompt = "Test prompt"
    prompt.options.temperature = 0.7
    prompt.options.max_tokens = None
    prompt.options.top_p = 1
    prompt.options.seed = None
    prompt.options.reasoning_effort = None
    prompt.options.disable_reasoning = None
    type(prompt).schema = None
    for key, value in option_overrides.items():
        setattr(prompt.options, key, value)
    return prompt


def _mock_model_map(model, mapping: dict):
    """Patch model_map property to return the given mapping."""
    return patch.object(type(model), 'model_map', new_callable=lambda: property(lambda self: mapping))


# --- reasoning_effort tests ---

@patch('llm_cerebras.cerebras.httpx.post')
@patch('llm_cerebras.cerebras.llm.get_key')
def test_reasoning_effort_included_in_request(mock_get_key, mock_post, gpt_oss_model):
    """reasoning_effort should be sent in the request body for gpt-oss-120b."""
    mock_get_key.return_value = "fake-api-key"
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "Test response"}}]
    }
    mock_post.return_value = mock_response

    prompt = _make_prompt(reasoning_effort="high")
    response = MagicMock()

    with _mock_model_map(gpt_oss_model, {"cerebras-gpt-oss-120b": "gpt-oss-120b"}):
        result = list(gpt_oss_model.execute(prompt, False, response, None))

    assert result == ["Test response"]
    call_kwargs = mock_post.call_args
    sent_data = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
    assert sent_data["reasoning_effort"] == "high"
    assert "disable_reasoning" not in sent_data


@patch('llm_cerebras.cerebras.httpx.post')
@patch('llm_cerebras.cerebras.llm.get_key')
def test_reasoning_effort_wrong_model_raises(mock_get_key, mock_post, cerebras_model):
    """reasoning_effort should raise ValueError on a non-gpt-oss-120b model."""
    mock_get_key.return_value = "fake-api-key"

    prompt = _make_prompt(reasoning_effort="medium")
    response = MagicMock()

    with _mock_model_map(cerebras_model, {"cerebras-llama3.1-8b": "llama3.1-8b"}):
        with pytest.raises(ValueError, match="reasoning_effort can only be used with the gpt-oss-120b model"):
            list(cerebras_model.execute(prompt, False, response, None))


# --- disable_reasoning tests ---

@patch('llm_cerebras.cerebras.httpx.post')
@patch('llm_cerebras.cerebras.llm.get_key')
def test_disable_reasoning_included_in_request(mock_get_key, mock_post, zai_glm_model):
    """disable_reasoning should be sent in the request body for zai-glm-4.7."""
    mock_get_key.return_value = "fake-api-key"
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "Test response"}}]
    }
    mock_post.return_value = mock_response

    prompt = _make_prompt(disable_reasoning=True)
    response = MagicMock()

    with _mock_model_map(zai_glm_model, {"cerebras-zai-glm-4.7": "zai-glm-4.7"}):
        result = list(zai_glm_model.execute(prompt, False, response, None))

    assert result == ["Test response"]
    call_kwargs = mock_post.call_args
    sent_data = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
    assert sent_data["disable_reasoning"] is True
    assert "reasoning_effort" not in sent_data


@patch('llm_cerebras.cerebras.httpx.post')
@patch('llm_cerebras.cerebras.llm.get_key')
def test_disable_reasoning_wrong_model_raises(mock_get_key, mock_post, cerebras_model):
    """disable_reasoning should raise ValueError on a non-zai-glm-4.7 model."""
    mock_get_key.return_value = "fake-api-key"

    prompt = _make_prompt(disable_reasoning=True)
    response = MagicMock()

    with _mock_model_map(cerebras_model, {"cerebras-llama3.1-8b": "llama3.1-8b"}):
        with pytest.raises(ValueError, match="disable_reasoning can only be used with the zai-glm-4.7 model"):
            list(cerebras_model.execute(prompt, False, response, None))


# --- options omitted when None ---

@patch('llm_cerebras.cerebras.httpx.post')
@patch('llm_cerebras.cerebras.llm.get_key')
def test_options_omitted_when_none(mock_get_key, mock_post, cerebras_model):
    """reasoning_effort and disable_reasoning should not appear in request when None."""
    mock_get_key.return_value = "fake-api-key"
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "Test response"}}]
    }
    mock_post.return_value = mock_response

    prompt = _make_prompt()  # both options default to None
    response = MagicMock()

    with _mock_model_map(cerebras_model, {"cerebras-llama3.1-8b": "llama3.1-8b"}):
        list(cerebras_model.execute(prompt, False, response, None))

    call_kwargs = mock_post.call_args
    sent_data = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
    assert "reasoning_effort" not in sent_data
    assert "disable_reasoning" not in sent_data


if __name__ == "__main__":
    pytest.main()
