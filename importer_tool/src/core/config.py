import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    server_version: str = "0.1.0"
    server_name: str = "ORKG Importer Tool"
    port: int = 8000
    host: str = "0.0.0.0"

    @classmethod
    def from_env(cls):
        return cls(
            server_version=os.getenv("SERVER_VERSION", cls.server_version),
            server_name=os.getenv("API_SERVER_NAME", cls.server_name),
            host=os.getenv("API_HOST", cls.host),
            port=int(os.getenv("API_PORT", str(cls.port))),
        )
