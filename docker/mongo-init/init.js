// MongoDB bootstrap — runs once on first container start (empty data volume).
// Credentials come from docker-compose environment / .env:
//   MONGO_INITDB_DATABASE, MONGO_APP_USER, MONGO_APP_PASSWORD

const dbName = process.env.MONGO_INITDB_DATABASE || "intent_system";
const appUser = process.env.MONGO_APP_USER || "intent_app";
const appPassword = process.env.MONGO_APP_PASSWORD;
if (!appPassword) {
  throw new Error("MONGO_APP_PASSWORD is required for MongoDB bootstrap");
}

const appDb = db.getSiblingDB(dbName);

appDb.createUser({
  user: appUser,
  pwd: appPassword,
  roles: [{ role: "readWrite", db: dbName }],
});

// Collections used by mongoengine (indexes are ensured at app startup).
["reasoning_logs", "interaction_logs", "execution_logs"].forEach((name) => {
  appDb.createCollection(name);
});

print(`MongoDB app user '${appUser}' ready on database '${dbName}'.`);
