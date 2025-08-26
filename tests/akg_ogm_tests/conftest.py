# =====================================================================================================================================================================
# The content of this file is modified from the following repository (twa - The World Avatar, see https://github.com/TheWorldAvatar/baselib):
# https://github.com/TheWorldAvatar/baselib/blob/cfcc8cce114fff05dcec5845678d450cd272ac36/python_wrapper/tests/conftest.py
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

import os
import shutil
import time
from pathlib import Path
from typing import get_type_hints

import pytest
import requests
from rdflib import XSD, Graph, Literal, URIRef

from akg.query import RdflibClient, SparqlClient

# ----------------------------------------------------------------------------------
# Constant and configuration
# ----------------------------------------------------------------------------------

BLAZEGRAPH_DOCKER_INTERNAL_PORT = 8080
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RESOURCE_DIR = os.path.join(str(Path(__file__).absolute().parent), "resources")
ENV_FILES_DIR = os.path.join(THIS_DIR, "env_files")
SECRETS_PATH = os.path.join(THIS_DIR, "dummy_services_secrets")
SECRETS_FILE_PATH = os.path.join(THIS_DIR, "dummy_services_secrets", "dummy_test_auth")
URL_FILE_PATH = os.path.join(THIS_DIR, "dummy_services_secrets", "dummy_test_url")
TEMP_ENV_FILE_DIR = os.path.join(THIS_DIR, "_temp_env_file")


# ----------------------------------------------------------------------------------
# Helper classes
# ----------------------------------------------------------------------------------

GEOSPATIAL_LAT_LON_TIME = (
    "http://www.bigdata.com/rdf/geospatial/literals/v1#lat-lon-time"
)

test_triples_for_check_exist = [
    ["http://s", "http://p0", "http://o", None],  # object property
    ["http://s", "http://p1", "http://o", XSD.string],  # data property
    [
        "http://s",
        "http://p2",
        "o",
        XSD.string.toPython(),
    ],  # data property with string
    ["http://s", "http://p3", 3, XSD.int.toPython()],  # data property with int
    [
        "http://s",
        "http://p4",
        3.14,
        XSD.double.toPython(),
    ],  # data property with double
    [
        "http://s",
        "http://p5",
        True,
        XSD.boolean.toPython(),
    ],  # data property with boolean
    [
        "http://s",
        "http://p6",
        "48.13188#11.54965#1379714400",
        GEOSPATIAL_LAT_LON_TIME,
    ],  # data property with custom datatype
]


def clear_loggers():
    """
    Remove handlers from all loggers. Method adopted from
    [this comment](https://github.com/pytest-dev/pytest/issues/5502#issuecomment-647157873).
    """
    import logging

    loggers = [logging.getLogger()] + list(logging.Logger.manager.loggerDict.values())
    for logger in loggers:
        handlers = getattr(logger, "handlers", [])
        for handler in handlers:
            logger.removeHandler(handler)


# ----------------------------------------------------------------------------------
# Pytest session related functions
# ----------------------------------------------------------------------------------


def pytest_sessionstart(session):
    """This will run before all the tests"""
    if os.path.exists(SECRETS_FILE_PATH):
        os.remove(SECRETS_FILE_PATH)
    if os.path.exists(URL_FILE_PATH):
        os.remove(URL_FILE_PATH)
    if os.path.exists(TEMP_ENV_FILE_DIR):
        shutil.rmtree(TEMP_ENV_FILE_DIR)


def pytest_sessionfinish(session):
    """This will run after all the tests"""
    if os.path.exists(SECRETS_FILE_PATH):
        os.remove(SECRETS_FILE_PATH)
    if os.path.exists(URL_FILE_PATH):
        os.remove(URL_FILE_PATH)
    if os.path.exists(TEMP_ENV_FILE_DIR):
        shutil.rmtree(TEMP_ENV_FILE_DIR)


# ----------------------------------------------------------------------------------
# Session-scoped test fixtures
# ----------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def get_service_url(session_scoped_container_getter):
    def _get_service_url(service_name, url_route):
        service = session_scoped_container_getter.get(service_name).network_info[0]
        service_url = f"http://localhost:{service.host_port}/{url_route}"

        # This will run only once per entire test session
        # It ensures that the requested Blazegraph Docker service is ready to accept SPARQL query/update
        service_available = False
        # timeout in 30 s
        timeout = 30
        start_time = time.time()
        while not service_available and (time.time() - start_time) < timeout:
            try:
                response = requests.head(service_url)
                if response.status_code != requests.status_codes.codes.not_found:
                    service_available = True
            except requests.exceptions.ConnectionError:
                time.sleep(3)

        if not service_available:
            raise RuntimeError(
                f"Blazegraph service did not become available within the timeout period: {timeout} seconds"
            )

        return service_url

    return _get_service_url


@pytest.fixture(scope="session")
def get_service_auth():
    def _get_service_auth(service_name):
        password_file = os.path.join(SECRETS_PATH, service_name + "_passwd.txt")
        user_file = os.path.join(SECRETS_PATH, service_name + "_user.txt")

        # read service auth from files
        username = ""
        password = ""
        if os.path.exists(user_file):
            with open(user_file) as f:
                username = f.read().strip()
        if os.path.exists(password_file):
            with open(password_file) as f:
                password = f.read().strip()

        return username, password

    return _get_service_auth


# ----------------------------------------------------------------------------------
# Module-scoped test fixtures
# ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def initialise_triple_store():
    # For more information regarding the registry, see: https://github.com/cambridge-cares/TheWorldAvatar/wiki/Docker%3A-Image-registry
    blazegraph = DockerContainer("ghcr.io/cambridge-cares/blazegraph:1.2.0")
    # the port is set as BLAZEGRAPH_DOCKER_INTERNAL_PORT to match with the value set in the docker image
    blazegraph.with_exposed_ports(BLAZEGRAPH_DOCKER_INTERNAL_PORT)

    with blazegraph as container:
        # It ensures that the requested Blazegraph Docker service is ready to accept SPARQL query/update
        service_available = False
        # timeout in 30 s
        timeout = 30
        start_time = time.time()
        while not service_available and (time.time() - start_time) < timeout:
            try:
                # Retrieve SPARQL endpoint
                endpoint = get_endpoint(container)
                response = requests.head(endpoint)
                if response.status_code != requests.status_codes.codes.not_found:
                    service_available = True
            except (requests.exceptions.ConnectionError, TypeError):
                time.sleep(3)

        if not service_available:
            raise RuntimeError(
                "Blazegraph service did not become available within the timeout period"
            )

        yield endpoint

        # Clear logger at the end of the test
        clear_loggers()


@pytest.fixture(scope="module")
def initialise_test_triples():
    # Create SparqlClient for testing
    sparql_client = RdflibClient()

    g = Graph()
    for tp in test_triples_for_check_exist:
        if tp[3] is None:
            g.add((URIRef(tp[0]), URIRef(tp[1]), URIRef(tp[2])))
        else:
            g.add((URIRef(tp[0]), URIRef(tp[1]), Literal(tp[2], datatype=tp[3])))
    sparql_client.upload(g)

    yield sparql_client

    # Clear logger at the end of the test
    clear_loggers()


# ----------------------------------------------------------------------------------
# Function-scoped test fixtures
# ----------------------------------------------------------------------------------


@pytest.fixture(scope="function")
def initialise_sparql_client():
    sparql_client = RdflibClient()
    sparql_client.update("delete where { ?s ?p ?o }")
    yield sparql_client
    sparql_client.update("delete where { ?s ?p ?o }")


# ----------------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------------


def host_docker_internal_to_localhost(endpoint: str):
    return endpoint.replace("host.docker.internal:", "localhost:")


def get_endpoint(docker_container):
    # Retrieve SPARQL endpoint for temporary testcontainer
    # endpoint acts as both Query and Update endpoint
    endpoint = (
        "http://"
        + docker_container.get_container_host_ip().replace("localnpipe", "localhost")
        + ":"
        + docker_container.get_exposed_port(BLAZEGRAPH_DOCKER_INTERNAL_PORT)
    )
    # 'kb' is default namespace in Blazegraph
    endpoint += "/blazegraph/namespace/kb/sparql"
    return endpoint
