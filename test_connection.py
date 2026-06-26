from pymongo import MongoClient

uri = "mongodb+srv://vu241fa04d03_db_user:smartai12345@cluster0.vms3bzc.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0"

try:
    client = MongoClient(uri, serverSelectionTimeoutMS=10000)
    client.admin.command("ping")
    print("✅ MongoDB Connected Successfully!")
except Exception as e:
    print("❌ Connection Failed")
    print(e)