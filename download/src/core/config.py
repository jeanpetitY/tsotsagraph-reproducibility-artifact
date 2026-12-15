import os
from dataclasses import dataclass, field


DEFAULT_HEADER = {"Accept": "application/sparql-results+json"}


@dataclass(frozen=True)
class Settings:
    server_version: str = "0.1.0"
    server_name: str = "Tsotsa Graph Download API"
    port: int = 8003
    host: str = "0.0.0.0"
    orkg_sparql_endpoint: str = "https://orkg.org/triplestore"
    header: dict[str, str] = field(default_factory=lambda: DEFAULT_HEADER.copy())

    @classmethod
    def from_env(cls):
        header = {"Accept": os.getenv("API_HEADER", DEFAULT_HEADER["Accept"])}
        return cls(
            server_version=os.getenv("SERVER_VERSION", cls.server_version),
            server_name=os.getenv("API_SERVER_NAME", cls.server_name),
            host=os.getenv("API_HOST", cls.host),
            port=int(os.getenv("API_PORT", str(cls.port))),
            orkg_sparql_endpoint=os.getenv("ORKG_SPARQL_ENDPOINT", cls.orkg_sparql_endpoint),
            header=header,
        )
