import pytest
import sys
import os

# Add backend directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


@pytest.fixture(scope="session")
def test_env():
    """Set test environment variables"""
    os.environ.setdefault('TONGYI_QIANWEN_API_KEY', 'test-api-key-for-testing')
    os.environ.setdefault('DATABASE_URL', 'sqlite:///:memory:')
    return os.environ


@pytest.fixture
def reset_database():
    """Reset database before each test"""
    from app.core.database import Base, engine
    from sqlalchemy import inspect
    from sqlalchemy.orm import sessionmaker
    
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        inspector = inspect(engine)
        for table_name in inspector.get_table_names():
            for table in Base.metadata.sorted_tables:
                if table.name == table_name:
                    session.execute(table.delete())
        session.commit()
    finally:
        session.close()
    yield


def pytest_configure(config):
    """Pytest configuration"""
    config.addinivalue_line("markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")
    config.addinivalue_line("markers", "unit: marks tests as unit tests")


def pytest_collection_modifyitems(config, items):
    """Modify test items during collection"""
    for item in items:
        # Add markers based on test file names
        if "test_api" in item.nodeid:
            item.add_marker(pytest.mark.integration)
        elif "test_tongyi" in item.nodeid or "test_chat_history" in item.nodeid:
            item.add_marker(pytest.mark.unit)