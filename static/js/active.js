let pendingDeleteId = null
let pendingInteractionId = null

function relativeTime(iso) {
  const diff = Date.now() - new Date(iso).getTime()
  const m = Math.floor(diff / 60000)
  if (m < 1)  return "just now"
  if (m < 60) return `${m}m ago`
  const h = Math.floor(m / 60)
  if (h < 24) return `${h}h ago`
  return `${Math.floor(h / 24)}d ago`
}

function actionVariant(action) {
  return action === "deny" || action === "delete" ? "error" : "accent"
}

function renderIntents(intents) {
  document.getElementById("loading").classList.add("hidden")
  document.getElementById("intent-count").textContent = intents.length

  if (intents.length === 0) {
    document.getElementById("empty-state").classList.remove("hidden")
    document.getElementById("intents-container").classList.add("hidden")
    return
  }

  document.getElementById("empty-state").classList.add("hidden")
  document.getElementById("intents-container").classList.remove("hidden")

  const tbody = document.getElementById("intents-tbody")
  tbody.replaceChildren()
  for (const intent of intents) {
    const intentId = String(intent.intent_id || "")
    const row = document.createElement("tr")

    const idCell = document.createElement("td")
    const idSpan = document.createElement("span")
    idSpan.className = "mono"
    idSpan.title = intentId
    idSpan.textContent = `${intentId.slice(0, 8)}…`
    idCell.appendChild(idSpan)

    const intentCell = document.createElement("td")
    const intentText = document.createElement("div")
    intentText.className = "intent-nl"
    intentText.title = String(intent.raw_intent || "")
    intentText.textContent = String(intent.raw_intent || intentId || "—")
    intentCell.appendChild(intentText)

    const ownerCell = document.createElement("td")
    ownerCell.className = "muted"
    ownerCell.textContent = String(intent.owner || "—")

    const createdCell = document.createElement("td")
    createdCell.className = "muted"
    createdCell.textContent = intent.created_at ? relativeTime(intent.created_at) : "—"

    const actionsCell = document.createElement("td")
    actionsCell.className = "text-right"
    actionsCell.style.whiteSpace = "nowrap"
    const auditLink = document.createElement("a")
    auditLink.className = "btn btn-ghost btn-sm"
    auditLink.href = `/intents/${encodeURIComponent(intentId)}/audit/`
    auditLink.textContent = "Audit Log"
    const deleteButton = document.createElement("button")
    deleteButton.className = "btn btn-ghost btn-sm delete-intent-btn"
    deleteButton.style.color = "var(--error)"
    deleteButton.style.borderColor = "rgba(239,68,68,0.3)"
    deleteButton.type = "button"
    deleteButton.textContent = "Delete"
    deleteButton.addEventListener("click", () => openDeleteModal(intentId))
    actionsCell.append(auditLink, deleteButton)

    row.append(idCell, intentCell, ownerCell, createdCell, actionsCell)
    tbody.appendChild(row)
  }
}

function renderDeletionPlan(plan) {
  const planEl = document.getElementById("delete-plan")
  const stepsEl = document.getElementById("delete-plan-steps")
  if (!plan || plan.length === 0) {
    planEl.classList.add("hidden")
    stepsEl.replaceChildren()
    return
  }
  const items = plan.map(step => {
    const tool = step.rollback_tool_id || step.tool_id || "—"
    const args = (step.rollback_arguments || step.arguments || []).join(" ")
    const irreversible = !step.rollback_tool_id
    const label = irreversible
      ? `${tool} (irreversible — no rollback)`
      : `${tool} ${args}`.trim()
    const item = document.createElement("li")
    item.textContent = label
    return item
  })
  stepsEl.replaceChildren(...items)
  planEl.classList.remove("hidden")
}

function resetDeleteModal() {
  pendingInteractionId = null
  document.getElementById("delete-plan").classList.add("hidden")
  document.getElementById("delete-plan-loading").classList.add("hidden")
  document.getElementById("delete-plan-steps").replaceChildren()
  document.getElementById("delete-error").classList.add("hidden")
  const btn = document.getElementById("delete-confirm")
  btn.disabled = false
  btn.textContent = "Confirm Delete"
}

async function openDeleteModal(intentId) {
  pendingDeleteId = intentId
  resetDeleteModal()
  document.getElementById("delete-modal").classList.remove("hidden")
  document.getElementById("delete-modal").style.display = "flex"
  document.getElementById("delete-plan-loading").classList.remove("hidden")
  document.getElementById("delete-confirm").disabled = true

  try {
    const result = await API.deleteIntent(intentId)
    document.getElementById("delete-plan-loading").classList.add("hidden")

    if (result.ok && result.status === "deleted") {
      closeDeleteModal()
      await loadIntents()
      return
    }

    if (!result.ok) {
      throw new Error(result.error || "Failed to load deletion plan.")
    }

    pendingInteractionId = result.interaction_id
    renderDeletionPlan(result.deletion_plan || [])
    document.getElementById("delete-confirm").disabled = false
  } catch (err) {
    document.getElementById("delete-plan-loading").classList.add("hidden")
    const errEl = document.getElementById("delete-error")
    errEl.textContent = err.message || "Failed to load deletion plan."
    errEl.classList.remove("hidden")
  }
}

function closeDeleteModal() {
  pendingDeleteId = null
  pendingInteractionId = null
  document.getElementById("delete-modal").style.display = "none"
  document.getElementById("delete-modal").classList.add("hidden")
  resetDeleteModal()
}

document.getElementById("delete-cancel").onclick = closeDeleteModal

document.getElementById("delete-confirm").onclick = async () => {
  if (!pendingDeleteId || !pendingInteractionId) return
  const btn = document.getElementById("delete-confirm")
  btn.disabled = true
  btn.replaceChildren()
  const spinner = document.createElement("span")
  spinner.className = "spinner"
  btn.append(spinner, document.createTextNode(" Deleting..."))
  document.getElementById("delete-error").classList.add("hidden")

  try {
    await API.confirmDeleteIntent(pendingDeleteId, pendingInteractionId, true)
    closeDeleteModal()
    await loadIntents()
  } catch (err) {
    const errEl = document.getElementById("delete-error")
    errEl.textContent = err.message || "Deletion failed."
    errEl.classList.remove("hidden")
    btn.disabled = false
    btn.textContent = "Confirm Delete"
  }
}

async function loadIntents() {
  try {
    const intents = await API.getActiveIntents()
    renderIntents(intents)
  } catch (err) {
    document.getElementById("loading").classList.add("hidden")
    const banner = document.getElementById("error-banner")
    banner.textContent = err.message || "Failed to load intents."
    banner.classList.remove("hidden")
  }
}

loadIntents()
setInterval(loadIntents, 30000)
