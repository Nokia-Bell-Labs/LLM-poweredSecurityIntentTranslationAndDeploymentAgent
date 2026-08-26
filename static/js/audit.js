const auditContext = document.getElementById("audit-context")
const INTENT_ID = auditContext.dataset.intentId

function makeElement(tag, className = "", text = null) {
  const element = document.createElement(tag)
  if (className) element.className = className
  if (text !== null) element.textContent = String(text)
  return element
}

function clearElement(element) {
  element.replaceChildren()
}

function formatTime(isoString) {
  if (!isoString) return "—"
  return new Date(isoString).toLocaleString()
}

function sortByCreatedAt(arr) {
  return [...(arr || [])].sort((a, b) => {
    const ta = a.created_at ? new Date(a.created_at).getTime() : 0
    const tb = b.created_at ? new Date(b.created_at).getTime() : 0
    return ta - tb
  })
}

function tryFormatJson(value) {
  if (!value) return ""
  try {
    return JSON.stringify(JSON.parse(value), null, 2)
  } catch {
    return String(value)
  }
}

function actionBadgeClass(action) {
  return action === "deny" || action === "delete" ? "error" : "accent"
}

function mutedTime(value) {
  const time = makeElement("span", "muted", formatTime(value))
  time.style.fontSize = "0.75rem"
  return time
}

function taskShell() {
  const item = makeElement("div", "task-item")
  const body = makeElement("div", "task-body")
  item.appendChild(body)
  return { item, body }
}

function renderEmptyOrItems(target, items, emptyText, renderItem) {
  clearElement(target)
  if (items.length === 0) {
    target.appendChild(makeElement("p", "muted", emptyText))
    return
  }
  items.forEach(item => target.appendChild(renderItem(item)))
}

function renderSubIntents(subIntents) {
  const target = document.getElementById("audit-sub-intents")
  clearElement(target)
  if (!subIntents || subIntents.length === 0) {
    target.classList.add("hidden")
    return
  }

  target.classList.remove("hidden")
  const heading = makeElement("p", "muted mb-sm", `Sub-intents (${subIntents.length})`)
  heading.style.fontSize = "0.85rem"
  target.appendChild(heading)
  const grid = makeElement("div", "summary-grid")

  subIntents.forEach(subIntent => {
    const item = makeElement("div", "summary-item")
    item.appendChild(makeElement("span", "muted", "Sub-intent"))
    const value = makeElement("span")
    const badge = makeElement(
      "span",
      `badge badge-${actionBadgeClass(subIntent.action)}`,
      subIntent.action || "—",
    )
    value.appendChild(badge)
    const raw = String(subIntent.raw_intent || "")
    value.appendChild(document.createTextNode(` ${raw.length > 80 ? raw.slice(0, 80) + "…" : raw}`))
    if (subIntent.planning_sub_intent_id) {
      value.appendChild(document.createTextNode(` · planning id: ${subIntent.planning_sub_intent_id}`))
    }
    const count = makeElement("span", "muted", ` (${subIntent.primary_task_count || 0} tasks)`)
    count.style.fontSize = "0.75rem"
    value.appendChild(count)
    item.appendChild(value)
    grid.appendChild(item)
  })
  target.appendChild(grid)
}

function renderReasoning(log) {
  const { item, body } = taskShell()
  const header = makeElement("div", "flex-between mb-sm")
  header.appendChild(makeElement("span", "task-tool", `${log.module || "—"} → ${log.operation || "—"}`))
  header.appendChild(mutedTime(log.created_at))
  body.append(header, makeElement("div", "task-args", log.summary || ""))
  return item
}

function renderInteraction(log) {
  const { item, body } = taskShell()
  const header = makeElement("div", "flex-between mb-sm")
  const type = makeElement("span", "task-tool badge badge-default", log.interaction_type || "—")
  type.style.fontSize = "0.7rem"
  header.append(type, mutedTime(log.created_at))
  body.append(header, makeElement("pre", "task-args", tryFormatJson(log.message)))

  if (log.user_response) {
    const response = makeElement("div", "mt-sm")
    response.style.paddingLeft = "10px"
    response.style.borderLeft = "2px solid var(--accent)"
    const label = makeElement("div", "muted", "User Response:")
    label.style.fontSize = "0.75rem"
    const value = makeElement("pre", "task-args", tryFormatJson(log.user_response))
    value.style.whiteSpace = "pre-wrap"
    value.style.marginTop = "0.25rem"
    response.append(label, value)
    body.appendChild(response)
  }
  return item
}

function executionDetail(label, value, color = "") {
  const detail = makeElement("div", "task-args mt-sm", `${label}: ${value}`)
  if (color) detail.style.color = color
  return detail
}

function renderExecution(log) {
  const { item, body } = taskShell()
  const header = makeElement("div", "flex-between mb-sm")
  const tool = makeElement("span", "task-tool", log.tool_id || "—")
  const taskId = makeElement("span", "muted", ` (${log.task_id || "—"})`)
  taskId.style.fontSize = "0.75rem"
  tool.appendChild(taskId)
  const status = makeElement("div")
  status.appendChild(makeElement(
    "span",
    `badge badge-${log.success ? "success" : "error"}`,
    log.success ? "Success" : "Failed",
  ))
  const time = mutedTime(log.created_at)
  time.style.marginLeft = "0.5rem"
  status.appendChild(time)
  header.append(tool, status)
  body.append(header, makeElement("div", "task-args", `Arguments: ${JSON.stringify(log.arguments || {})}`))
  if (log.stdout) body.appendChild(executionDetail("STDOUT", log.stdout, "var(--muted)"))
  if (log.stderr) body.appendChild(executionDetail("STDERR", log.stderr, "var(--muted)"))
  if (log.error) body.appendChild(executionDetail("ERROR", log.error, "var(--error)"))
  return item
}

function renderAuditData(data) {
  document.getElementById("loading").classList.add("hidden")
  document.getElementById("audit-container").classList.remove("hidden")

  const intent = data.intent || {}
  document.getElementById("audit-intent-nl").textContent =
    intent.raw_intent || "No intent text available"
  const badge = document.getElementById("audit-action-badge")
  badge.textContent = intent.action || "Unknown"
  badge.className = `badge badge-${actionBadgeClass(intent.action)}`
  renderSubIntents(data.sub_intents)

  const retention = document.getElementById("audit-retention-note")
  const retentionDays = data.notes && data.notes.reasoning_retention_days
  if (retentionDays) {
    retention.textContent = `Reasoning logs are retained for ${retentionDays} days; older entries may be missing.`
    retention.classList.remove("hidden")
  } else {
    retention.classList.add("hidden")
  }

  const reasoning = sortByCreatedAt(data.reasoning)
  const interactions = sortByCreatedAt(data.interactions)
  const executions = sortByCreatedAt(data.executions)
  document.getElementById("count-reasoning").textContent = reasoning.length
  document.getElementById("count-interaction").textContent = interactions.length
  document.getElementById("count-execution").textContent = executions.length

  renderEmptyOrItems(document.getElementById("list-reasoning"), reasoning, "No reasoning logs found.", renderReasoning)
  renderEmptyOrItems(document.getElementById("list-interaction"), interactions, "No interactions recorded.", renderInteraction)
  renderEmptyOrItems(document.getElementById("list-execution"), executions, "No execution logs found.", renderExecution)

  document.querySelectorAll(".tab").forEach(tab => {
    tab.onclick = () => {
      document.querySelectorAll(".tab").forEach(item => item.classList.remove("active"))
      document.querySelectorAll(".tab-panel").forEach(panel => panel.classList.remove("active"))
      tab.classList.add("active")
      document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active")
    }
  })
}

;(async () => {
  try {
    renderAuditData(await API.getAuditLogs(INTENT_ID))
  } catch (err) {
    document.getElementById("loading").classList.add("hidden")
    const banner = document.getElementById("error-banner")
    banner.textContent = err.message || "Failed to load audit logs."
    banner.classList.remove("hidden")
  }
})()
