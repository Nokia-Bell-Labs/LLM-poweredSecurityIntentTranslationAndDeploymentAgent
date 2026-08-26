const API = (() => {
  const BASE = "/api"

  async function request(path, options = {}) {
    // Include Django CSRF token on all mutating requests
    const csrfToken = document.cookie
      .split("; ")
      .find(r => r.startsWith("csrftoken="))
      ?.split("=")[1]

    const res = await fetch(`${BASE}${path}`, {
      headers: {
        "Content-Type": "application/json",
        "X-CSRFToken": csrfToken || "",
        ...options.headers,
      },
      ...options,
    })

    const text = await res.text()
    let data = null
    if (text) {
      try {
        data = JSON.parse(text)
      } catch {
        data = { error: "Invalid JSON from server" }
      }
    }
    if (!res.ok) {
      const err = new Error(
        (data && (data.detail || data.error)) || "Request failed"
      )
      err.status = res.status
      err.data = data
      throw err
    }
    return data
  }

  const segment = value => encodeURIComponent(String(value))

  return {
    startIntent: (rawIntent, userId) =>
      request("/intents/start/", {
        method: "POST",
        body: JSON.stringify({ raw_intent: rawIntent, user_id: userId }),
      }),

    getStatus: (sessionId) =>
      request(`/intents/${segment(sessionId)}/status/`),

    submitClarification: (sessionId, userResponse) =>
      request(`/intents/${segment(sessionId)}/clarify/`, {
        method: "POST",
        body: JSON.stringify({ user_response: userResponse }),
      }),

    approveIRM: (sessionId, approved, feedback = null) =>
      request(`/intents/${segment(sessionId)}/approve-irm/`, {
        method: "POST",
        body: JSON.stringify({ approved, feedback }),
      }),

    approveQueue: (sessionId, approved) =>
      request(`/intents/${segment(sessionId)}/approve-queue/`, {
        method: "POST",
        body: JSON.stringify({ approved }),
      }),

    approveRollback: (sessionId, approved) =>
      request(`/intents/${segment(sessionId)}/approve-rollback/`, {
        method: "POST",
        body: JSON.stringify({ approved }),
      }),

    getActiveIntents: () =>
      request("/intents/active/"),

    deleteIntent: (intentId) =>
      request(`/intents/${segment(intentId)}/`, { method: "DELETE" }),

    confirmDeleteIntent: (intentId, interactionId, approved) =>
      request(`/intents/${segment(intentId)}/confirm-delete/`, {
        method: "POST",
        body: JSON.stringify({ interaction_id: interactionId, approved }),
      }),

    getExecutionLogs: (intentId) =>
      request(`/intents/${segment(intentId)}/logs/`),

    getAuditLogs: (intentId) =>
      request(`/intents/${segment(intentId)}/audit/`),
  }
})()
