"""Shared objects for the tests: they are built once per test run."""
import pytest

from tormer.engine import Engine


@pytest.fixture(scope='session')
def eng():
    """The engine with the model, the tokenizer and the trained search from out/ (all three are in the repository)."""
    e = Engine.load()
    assert e.model is not None, 'out/model.json is missing'
    return e


@pytest.fixture(scope='session')
def graph(eng):
    return eng.G


@pytest.fixture(scope='session')
def solver(eng):
    return eng.solver
