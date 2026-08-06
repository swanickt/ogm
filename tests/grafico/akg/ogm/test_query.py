import pytest

from rdflib import Graph, URIRef, Literal, XSD

from grafico.akg.query import RdflibClient, SparqlClient


class DummySPARQL:
    def __init__(self, ret):
        self._ret = ret
        self.last_query = None
        self.method = None

    def setReturnFormat(self, fmt):
        pass

    def setQuery(self, q):
        self.last_query = q

    def setMethod(self, method):
        self.method = method

    class _Resp:
        def __init__(self, ret):
            self._ret = ret

        def convert(self):
            return self._ret

    def query(self):
        return self._Resp(self._ret)


def test_rdflibclient_select_and_ask():
    g = Graph()
    s = URIRef("http://example.org/s")
    p = URIRef("http://example.org/p")
    o = Literal("x")
    g.add((s, p, o))

    client = RdflibClient(g)

    rows = client.query("SELECT ?s ?p ?o WHERE { ?s ?p ?o }")
    assert isinstance(rows, list)
    assert any(r["s"] == str(s) and r["p"] == str(p) and r["o"] == "x" for r in rows)

    exists = client.query("ASK { ?s ?p ?o }", ask=True)
    assert exists is True


def test_sparqlclient_select_optional_vars(monkeypatch):
    # Simulate SELECT with OPTIONAL variables missing in some rows
    ret = {
        "head": {"vars": ["cell", "first", "rest"]},
        "results": {
            "bindings": [
                {
                    "cell": {
                        "type": "uri",
                        "value": "http://www.w3.org/1999/02/22-rdf-syntax-ns#nil",
                    }
                },
                {
                    "cell": {"type": "bnode", "value": "t208"},
                    "first": {
                        "type": "literal",
                        "datatype": "http://www.w3.org/2001/XMLSchema#boolean",
                        "value": "true",
                    },
                    "rest": {"type": "bnode", "value": "t209"},
                },
                {
                    "cell": {"type": "bnode", "value": "t209"},
                    "first": {
                        "type": "literal",
                        "datatype": "http://www.w3.org/2001/XMLSchema#boolean",
                        "value": "true",
                    },
                    "rest": {"type": "bnode", "value": "t210"},
                },
                {
                    "cell": {"type": "bnode", "value": "t210"},
                    "first": {
                        "type": "literal",
                        "datatype": "http://www.w3.org/2001/XMLSchema#boolean",
                        "value": "true",
                    },
                    "rest": {
                        "type": "uri",
                        "value": "http://www.w3.org/1999/02/22-rdf-syntax-ns#nil",
                    },
                },
            ]
        },
    }

    client = SparqlClient("http://dummy-endpoint")
    client.sparql = DummySPARQL(ret)

    rows = client.query("SELECT ?cell ?first ?rest WHERE { ?s ?p ?o }")
    assert isinstance(rows, list)
    assert len(rows) == 4
    # Row 0 has only cell
    assert rows[0]["cell"].endswith("#nil")
    assert rows[0]["first"] is None
    assert rows[0]["rest"] is None
    # Row 1 has all three
    assert rows[1]["cell"] == "t208"
    assert rows[1]["first"] == "true"
    assert rows[1]["rest"] == "t209"


def test_sparqlclient_ask_boolean(monkeypatch):
    ret = {"boolean": True}
    client = SparqlClient("http://dummy-endpoint")
    client.sparql = DummySPARQL(ret)

    # auto-detected boolean
    assert client.query("ASK { ?s ?p ?o }") is True
    # explicit ask=True
    assert client.query("ASK { ?s ?p ?o }", ask=True) is True


@pytest.mark.parametrize(
    "s,p,o,data_type,expected_result",
    [
        (
            "http://s",
            "http://p0",
            "http://o",
            None,
            True,
        ),  # <http://s> <http://p> <http://o> - object property
        (
            "http://s",
            "http://p1",
            "http://o",
            XSD.string,
            True,
        ),  # <http://s> <http://p> "http://o"^^xsd:string - data property
        (
            "http://s",
            "http://p2",
            "o",
            XSD.string.toPython(),
            True,
        ),  # <http://s> <http://p> "o"^^xsd:string - data property with string
        (
            "http://s",
            "http://p3",
            3,
            XSD.int.toPython(),
            True,
        ),  # <http://s> <http://p> "3"^^xsd:int - data property with int
        (
            "http://s",
            "http://p4",
            3.14,
            XSD.double.toPython(),
            True,
        ),  # <http://s> <http://p> "3.14"^^xsd:double - data property with float
        (
            "http://s",
            "http://p5",
            True,
            XSD.boolean.toPython(),
            True,
        ),  # <http://s> <http://p> "true"^^xsd:boolean - data property with boolean
        (
            "http://s",
            "http://p6",
            "48.13188#11.54965#1379714400",
            "http://www.bigdata.com/rdf/geospatial/literals/v1#lat-lon-time",
            True,
        ),  # <http://s> <http://p> "48.13188#11.54965#1379714400"^^<http://www.bigdata.com/rdf/geospatial/literals/v1#lat-lon-time> - data property with custom datatype
        (None, None, None, None, True),  # ?s ?p ?o
        (None, None, "http://o", None, True),  # ?s ?p <http://o>
        (None, None, "http://o", XSD.string, True),  # ?s ?p "http://o"^^xsd:string
        (None, "http://p0", None, None, True),  # ?s <http://p0> ?o
        ("http://s", None, None, None, True),  # <http://s> ?p ?o
        (None, "http://random", None, None, False),  # ?s <http://random> ?o
        ("http://random", None, None, None, False),  # <http://random> ?p ?o
        (None, None, "http://random", None, False),  # ?s ?p <http://random>
    ],
)
def test_check_if_triple_exist(
    initialise_test_triples, s, p, o, data_type, expected_result
):
    sparql_client = initialise_test_triples
    assert sparql_client.check_if_triple_exist(s, p, o, data_type) == expected_result


def test_sparqlclient_basic_auth_from_env(monkeypatch):
    monkeypatch.setenv("SPARQL_USER", "alice")
    monkeypatch.setenv("SPARQL_PASSWORD", "s3cret")

    client = SparqlClient("http://dummy-endpoint")

    assert client.sparql.user == "alice"
    assert client.sparql.passwd == "s3cret"
    assert client.sparql.http_auth == "BASIC"


def test_sparqlclient_no_auth_when_env_unset(monkeypatch):
    monkeypatch.delenv("SPARQL_USER", raising=False)
    monkeypatch.delenv("SPARQL_PASSWORD", raising=False)

    client = SparqlClient("http://dummy-endpoint")

    assert client.sparql.user is None
    assert client.sparql.passwd is None


def test_sparqlclient_partial_auth_raises(monkeypatch):
    monkeypatch.setenv("SPARQL_USER", "alice")
    monkeypatch.delenv("SPARQL_PASSWORD", raising=False)

    with pytest.raises(ValueError, match="SPARQL_USER and SPARQL_PASSWORD"):
        SparqlClient("http://dummy-endpoint")
