import requests
from src.core.config import Settings
from dotenv import load_dotenv

load_dotenv()

class SPARQLClient:
    def __init__(self):
        self.settings = Settings.from_env()

    def query(self, sparql_query: str):
        return self.query_endpoint(self.settings.orkg_sparql_endpoint, sparql_query)

    def query_post(self, sparql_query: str):
        response = requests.post(
            self.settings.orkg_sparql_endpoint,
            data={"query": sparql_query},
            headers=self.settings.header,
        )
        if response.status_code != 200:
            raise Exception(f"SPARQL query failed with status code {response.status_code}: {response.text}")

        return response.json()

    def query_endpoint(self, endpoint: str, sparql_query: str):
        response = requests.get(
            endpoint,
            params={"query": sparql_query},
            headers=self.settings.header,
        )
        if response.status_code != 200:
            raise Exception(f"SPARQL query failed with status code {response.status_code}: {response.text}")
       
        return response.json()

    def query_raw(self, sparql_query: str, accept: str) -> str:
        headers = {**self.settings.header, "Accept": accept}
        response = requests.post(
            self.settings.orkg_sparql_endpoint,
            data={"query": sparql_query},
            headers=headers,
        )
        if response.status_code != 200:
            raise Exception(f"SPARQL query failed with status code {response.status_code}: {response.text}")

        return response.text
