from pymongo import MongoClient
from pymongo.errors import PyMongoError
from .config import settings

_client = None


def database():
    global _client
    if _client is None:
        _client = MongoClient(settings.mongodb_url, serverSelectionTimeoutMS=1200)
    return _client[settings.mongodb_database]


def collection(name: str):
    return database()[name]


def mongo_available() -> bool:
    try:
        database().command("ping")
        return True
    except PyMongoError:
        return False
