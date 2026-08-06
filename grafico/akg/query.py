# =====================================================================================================================================================================
# The content of this file is modified from the following repository (twa - The World Avatar, see https://github.com/TheWorldAvatar/baselib):
# https://github.com/TheWorldAvatar/baselib/blob/cfcc8cce114fff05dcec5845678d450cd272ac36/python_wrapper/twa/kg_operations/sparql_client.py
# The purpose of modification is to:
# - Improve Pythonic design
# - Remove dependencies on Java libraries
# - Ensure compatibility with the latest version of Pydantic AI
# - Make it more lightweight
# The implemented modifications introduce breaking changes to the original code, so the development is done separately here
# In the future, this file could be opened as a pull request to the original repository
# Or as a pull request to the pydantic-ai repository
# =====================================================================================================================================================================
# The original license is reproduced below (https://github.com/TheWorldAvatar/baselib/blob/5427154546c08a3c6e5219f8c84016ae8ccc9db6/LICENSE.txt):
#   Copyright (C) Prof. Markus Kraft (mk306@cam.ac.uk), Cambridge CARES (https://www.cares.cam.ac.uk/), the Computational Modelling Group (https://como.ceb.cam.ac.uk/),
#   and Computational Modelling Cambridge Ltd. (https://cmcl.io).
#   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"),
#   to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
#   and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#   The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
#   WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# =====================================================================================================================================================================


from abc import ABC, abstractmethod
import os
import urllib.request
from typing import Any, Dict, List, Set, Union

from rdflib import Graph, Literal
from SPARQLWrapper import BASIC, JSON, SPARQLWrapper
import SPARQLWrapper.Wrapper as sparql_wrapper_module


_SPARQL_PROXY_CONFIGURED = False


def _configure_sparql_socks_proxy() -> None:
    """Optionally install a SOCKS proxy handler for urllib (used by SPARQLWrapper).

    Controlled by env vars:
      - AKG_USE_SPARQL_PROXY: "1"/"true"/"yes" to enable
      - AKG_SOCKS_HOST: proxy host (default 127.0.0.1)
      - AKG_SOCKS_PORT: proxy port (default 1080)
    """

    global _SPARQL_PROXY_CONFIGURED
    if _SPARQL_PROXY_CONFIGURED:
        return

    use_proxy = os.getenv("AKG_USE_SPARQL_PROXY", "").lower() in {
        "1",
        "true",
        "yes",
    }
    if not use_proxy:
        _SPARQL_PROXY_CONFIGURED = True
        return

    host = os.getenv("AKG_SOCKS_HOST", "127.0.0.1")
    port = int(os.getenv("AKG_SOCKS_PORT", "1080"))

    import socks
    from sockshandler import SocksiPyHandler

    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        SocksiPyHandler(socks.SOCKS5, host, port),
    )
    # Patch SPARQLWrapper's local urlopener to avoid global urllib opener changes
    sparql_wrapper_module.urlopener = opener.open
    _SPARQL_PROXY_CONFIGURED = True


def _trim_iri(iri: Union[str, List[str]]) -> Union[str, List[str]]:
    if isinstance(iri, list):
        for i in range(len(iri)):
            iri[i] = _trim_iri(iri[i])
    else:
        iri = iri.strip().lstrip("<").rstrip(">")
    return iri


class QueryClient(ABC):
    @abstractmethod
    def query(self, q: str, ask: bool = False) -> Union[bool, List[Dict[str, Any]]]:
        """
        Run a read/query operation (SPARQL or Cypher).

        For SELECT queries, returns a list of row-dicts: [{ var1: value1, var2: value2, … }, …].
        For ASK queries (ask=True or when endpoint returns a boolean result), returns a bool.
        """
        pass

    @abstractmethod
    def update(self, u: str) -> None:
        """
        Run a write/update operation (SPARQL Update or Cypher write).
        """
        pass

    @abstractmethod
    def upload(self, graph: Graph) -> None:
        """
        Upload a graph to the store.
        """
        pass

    def delete_and_insert_graphs(self, g_to_delete: Graph, g_to_insert: Graph):
        update = f"""DELETE {{ {g_to_delete.serialize(format="nt")} }}
                     INSERT {{ {g_to_insert.serialize(format="nt")} }}
                     WHERE {{}}"""
        self.update(update)

    def get_outgoing_and_attributes(
        self, node_iris: Set[str]
    ) -> Dict[str, Dict[str, Set[Any]]]:
        result = {}
        if isinstance(node_iris, str):
            node_iris = [node_iris]
        if isinstance(node_iris, list):
            node_iris = set(node_iris)
        if not node_iris:
            return result
        query = f"""SELECT ?s ?p ?o WHERE {{VALUES ?s {{ {" ".join([f"<{_trim_iri(iri)}>" for iri in node_iris])} }} ?s ?p ?o.}}"""
        response = self.query(query)
        try:
            for r in response:
                if r["s"] not in result:
                    result[r["s"]] = {}
                if r["p"] not in result[r["s"]]:
                    result[r["s"]][r["p"]] = set()
                result[r["s"]][r["p"]].add(r["o"])
        except KeyError as e:
            raise KeyError(f"Unexpected response format: {response}") from e
        return result

    def get_amount_of_triples(self):
        return self.query("SELECT (COUNT(*) as ?triples) WHERE { ?s ?p ?o}")[0][
            "triples"
        ]

    def check_if_triple_exist(
        self, s: str, p: str, o: Any, data_type: str = None
    ) -> bool:
        """
        This function checks if the given triple exists in the knowledge graph.

        Args:
            s (str): Subject IRI
            p (str): Predicate IRI
            o (Any): Object IRI or literal value
            data_type (str): Data type of the object literal

        Returns:
            bool: True if the triple exists, False otherwise
        """
        s = "?s" if s is None else f"<{_trim_iri(s)}>"
        p = "?p" if p is None else f"<{_trim_iri(p)}>"
        o = (
            "?o"
            if o is None
            else (
                f"<{_trim_iri(o)}>"
                if data_type is None
                else Literal(o, datatype=_trim_iri(data_type))._literal_n3()
            )
        )
        query = f"""ASK {{{s} {p} {o}.}}"""
        return self.query(query, ask=True)

    def get_all_instances_of_class(self, class_iri: str) -> List[str]:
        """
        This function returns all instances of the given class.

        Args:
            class_iri (str): IRI of the class

        Returns:
            List[str]: List of IRIs of all instances of the given class
        """
        # Prepare query string
        query = f"""SELECT ?iri WHERE {{ ?iri a <{class_iri}> }}"""

        # Perform query
        response = self.query(query)

        return [list(r.values())[0] for r in response]


class RdflibClient(QueryClient):
    """A QueryClient that uses rdflib to query a local RDF graph."""

    def __init__(self, store: Graph = None):
        self.store = store or Graph()

    def query(self, q: str, ask: bool = False):
        # rdflib returns a generator of ResultRow
        results = self.store.query(q)
        if ask:
            return results.askAnswer
        else:
            return [
                {var.toPython()[1:]: row[var].toPython() for var in results.vars}
                for row in results
            ]

    def update(self, u: str):
        self.store.update(u)

    def upload(self, g: Graph):
        self.store += g


class SparqlClient(QueryClient):
    """A QueryClient that uses SPARQLWrapper to query a remote SPARQL endpoint."""

    def __init__(self, endpoint_url: str):
        _configure_sparql_socks_proxy()
        self.endpoint_url = endpoint_url
        self.sparql = SPARQLWrapper(self.endpoint_url)
        self.sparql.setReturnFormat(JSON)
        # Optional HTTP BASIC auth for triplestores fronted by a public Railway
        # domain (Modal jobs cannot reach Railway private DNS).
        user = os.getenv("SPARQL_USER")
        password = os.getenv("SPARQL_PASSWORD")
        if user and password:
            self.sparql.setHTTPAuth(BASIC)
            self.sparql.setCredentials(user, password)
        elif user or password:
            raise ValueError(
                "SPARQL_USER and SPARQL_PASSWORD must both be set or both unset"
            )

    def query(self, q: str, ask: bool = False):
        self.sparql.setQuery(q)
        ret = self.sparql.query().convert()
        # ASK queries may yield a JSON with a top-level boolean
        if ask or (isinstance(ret, dict) and "boolean" in ret):
            try:
                return bool(ret["boolean"]) if isinstance(ret, dict) else bool(ret)
            except Exception as e:
                raise ValueError(f"Error parsing SPARQL ASK response: {e}")
        # SELECT results: ret["results"]["bindings"] is a list of dicts with { var: { "value": str, ... } }
        try:
            vars_list = ret.get("head", {}).get("vars", [])
            bindings = ret.get("results", {}).get("bindings", [])
            rows: List[Dict[str, Any]] = []
            for b in bindings:
                row: Dict[str, Any] = {}
                for v in vars_list:
                    cell = b.get(v)
                    row[v] = None if cell is None else cell.get("value")
                rows.append(row)
            return rows
        except Exception as e:
            raise ValueError(f"Error parsing SPARQL SELECT response: {e}")

    def update(self, u: str):
        self.sparql.setMethod("POST")
        self.sparql.setQuery(u)
        self.sparql.query()

    def upload(self, g: Graph):
        update = f"""INSERT DATA {{ {g.serialize(format="nt")} }}"""
        self.update(update)


# TODO Add a CypherClient for Neo4j or similar labelled property graph
# TODO Add a GraphQLClient for querying GraphQL APIs?
# TODO SQLClient? MongoDBClient? OXM?
# TODO query builder for SPARQL, Cypher, GraphQL, SQL, etc.
