from __future__ import annotations

from rdflib import Graph, URIRef

import grafico.akg.ogm.utils as ogm_utils
from grafico.akg.ogm.codecs import ObjectReferenceCodec


class _DummyObject:
    def __init__(self, instance_iri: str):
        self.instance_iri = instance_iri


def test_stage43b2_object_reference_codec_does_not_use_to_set(monkeypatch):
    def _raise_on_to_set(_value):
        raise AssertionError("ObjectReferenceCodec should normalize values locally")

    monkeypatch.setattr(ogm_utils, "to_set", _raise_on_to_set)

    g = Graph()
    subject = URIRef("https://example.org/stage43b2_codec/subject")
    predicate = URIRef("https://example.org/stage43b2_codec/predicate")
    codec = ObjectReferenceCodec()

    codec.encode_subject_value(
        g,
        subject,
        predicate,
        None,
        [
            _DummyObject("https://example.org/stage43b2_codec/child-a"),
            "https://example.org/stage43b2_codec/child-b",
        ],
    )

    assert set(g.objects(subject, predicate)) == {
        URIRef("https://example.org/stage43b2_codec/child-a"),
        URIRef("https://example.org/stage43b2_codec/child-b"),
    }
