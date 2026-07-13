import pytest
from unittest.mock import Mock, patch, MagicMock
import requests
from app.services.tongyi_qianwen import TongyiQianwenService


class TestTongyiQianwenService:
    """Test Tongyi Qianwen API service"""

    @pytest.fixture
    def mock_settings(self):
        """Mock settings for testing"""
        with patch('app.services.tongyi_qianwen.settings') as mock_settings:
            mock_settings.TONGYI_QIANWEN_API_KEY = "test-api-key"
            mock_settings.TONGYI_QIANWEN_API_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
            yield mock_settings

    def test_service_initialization(self, mock_settings):
        """Test service initialization"""
        service = TongyiQianwenService()
        
        assert service.api_key == "test-api-key"
        assert "dashscope.aliyuncs.com" in service.api_url

    def test_generate_response_without_api_key(self):
        """Test generating response without API key raises error"""
        with patch('app.services.tongyi_qianwen.settings') as mock_settings:
            mock_settings.TONGYI_QIANWEN_API_KEY = ""
            
            service = TongyiQianwenService()
            
            with pytest.raises(ValueError, match="API key not configured"):
                service.generate_response([{"role": "user", "content": "Hello"}])

    @patch('app.services.tongyi_qianwen.requests.post')
    def test_generate_response_success(self, mock_post, mock_settings):
        """Test successful API response"""
        mock_response = Mock()
        mock_response.json.return_value = {
            "output": {
                "choices": [
                    {
                        "message": {
                            "content": "Hello! How can I help you?"
                        }
                    }
                ]
            }
        }
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response
        
        service = TongyiQianwenService()
        result = service.generate_response([{"role": "user", "content": "Hello"}])
        
        assert result == "Hello! How can I help you?"
        mock_post.assert_called_once()

    @patch('app.services.tongyi_qianwen.requests.post')
    def test_generate_response_api_error(self, mock_post, mock_settings):
        """Test API request error handling"""
        mock_post.side_effect = requests.exceptions.ConnectionError("Connection failed")
        
        service = TongyiQianwenService()
        
        with pytest.raises(Exception, match="API request failed"):
            service.generate_response([{"role": "user", "content": "Hello"}])

    @patch('app.services.tongyi_qianwen.requests.post')
    def test_generate_response_invalid_format(self, mock_post, mock_settings):
        """Test invalid response format handling"""
        mock_response = Mock()
        mock_response.json.return_value = {"error": "invalid format"}
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response
        
        service = TongyiQianwenService()
        
        with pytest.raises(Exception, match="Unexpected response format"):
            service.generate_response([{"role": "user", "content": "Hello"}])

    def test_generate_response_with_empty_messages(self, mock_settings):
        """Test generating response with empty messages"""
        service = TongyiQianwenService()
        
        # Should still work with empty messages
        with patch('app.services.tongyi_qianwen.requests.post') as mock_post:
            mock_response = Mock()
            mock_response.json.return_value = {
                "output": {
                    "choices": [
                        {"message": {"content": "Response"}}
                    ]
                }
            }
            mock_response.raise_for_status = Mock()
            mock_post.return_value = mock_response
            
            result = service.generate_response([])
            assert result == "Response"

    @patch('app.services.tongyi_qianwen.requests.post')
    def test_headers_configuration(self, mock_post, mock_settings):
        """Test correct headers are sent to API"""
        mock_response = Mock()
        mock_response.json.return_value = {
            "output": {"choices": [{"message": {"content": "Test"}}]}
        }
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response
        
        service = TongyiQianwenService()
        service.generate_response([{"role": "user", "content": "test"}])
        
        # Check headers
        call_args = mock_post.call_args
        headers = call_args.kwargs.get('headers', {}) if call_args.kwargs else call_args[1].get('headers', {})
        
        assert "Authorization" in headers
        assert headers["Authorization"] == "Bearer test-api-key"
        assert "Content-Type" in headers
        assert headers["Content-Type"] == "application/json"

    @patch('app.services.tongyi_qianwen.requests.post')
    def test_payload_structure(self, mock_post, mock_settings):
        """Test correct payload structure"""
        mock_response = Mock()
        mock_response.json.return_value = {
            "output": {"choices": [{"message": {"content": "Test"}}]}
        }
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response
        
        service = TongyiQianwenService()
        service.generate_response([{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}])
        
        # Check payload
        call_args = mock_post.call_args
        data = call_args.kwargs.get('data') if call_args.kwargs else call_args[1].get('data')
        
        import json
        payload = json.loads(data)
        
        assert payload["model"] == "qwen-turbo"
        assert "input" in payload
        assert "messages" in payload["input"]
        assert len(payload["input"]["messages"]) == 2