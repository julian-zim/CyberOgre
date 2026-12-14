"""Send chat data and model imports only to the local Ollama server."""
import ipaddress
import os
from urllib.parse import urlsplit, urlunsplit

import requests

import config


def local_host() -> str:
    url = urlsplit(config.OLLAMA_HOST)
    host = '127.0.0.1' if url.hostname == 'localhost' else url.hostname
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        raise ValueError('OLLAMA_HOST must point to a loopback address.') from None
    if (not address.is_loopback or url.scheme not in {'http', 'https'} or url.username is not None
            or url.password is not None or url.path not in {'', '/'} or url.query or url.fragment):
        raise ValueError('OLLAMA_HOST must point to a loopback address.')
    netloc = f'[{address}]' if address.version == 6 else str(address)
    if url.port is not None:
        netloc += f':{url.port}'
    return urlunsplit((url.scheme, netloc, '', '', ''))


def ollama_environment() -> dict[str, str]:
    return dict(os.environ, OLLAMA_HOST=local_host())


def model_key(name: str) -> str:
    return name.removesuffix(':latest')


class OllamaClient:
    def __init__(self):
        self.host = local_host()
        self.session = requests.Session()
        self.session.trust_env = False
        self.checked: dict[str, dict] = {}

    def request(self, route: str, payload: dict | None = None, timeout: int = 30) -> dict:
        try:
            if payload is None:
                response = self.session.get(self.host + route, timeout=timeout, allow_redirects=False)
            else:
                response = self.session.post(self.host + route, json=payload, timeout=timeout, allow_redirects=False)
            if 300 <= response.status_code < 400:
                raise ValueError('Unexpected redirect from local Ollama.')
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            raise ValueError(f'Local Ollama request {route} failed: {error}') from None

    def models(self) -> dict[str, dict]:
        return {model_key(model['name']): model for model in self.request('/api/tags')['models']}

    def require_local_model(self, model: str) -> dict:
        key = model_key(model)
        if key in self.checked:
            return self.checked[key]
        installed = self.models().get(key)
        if installed is None or not installed.get('size') or key.endswith(('-cloud', ':cloud')):
            raise ValueError(f'Expected an installed local Ollama model: {model}.')
        info = self.request('/api/show', {'model': model})
        if info.get('remote_host') or info.get('remote_model'):
            raise ValueError(f'Ollama model {model} points to a remote service.')
        self.checked[key] = installed
        return installed

    def generate(self, model: str, messages: list[dict], options: dict, response_format: dict | None = None) -> str:
        self.require_local_model(model)
        payload = {'model': model, 'messages': messages, 'stream': False, 'options': options}
        if response_format is not None:
            payload['format'] = response_format
        result = self.request('/api/chat', payload, timeout=300)
        return result['message']['content']
