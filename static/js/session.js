// ─────────────────────────────────────────────────────────────────────────────
// session.js — Pipeline state machine for session.html
// ─────────────────────────────────────────────────────────────────────────────

const sessionContext = document.getElementById("session-context")
const SESSION_ID = sessionContext.dataset.sessionId
const API_BASE = sessionContext.dataset.apiBase

function makeElement(tag, className = "", text = null) {
  const element = document.createElement(tag)
  if (className) element.className = className
  if (text !== null) element.textContent = String(text)
  return element
}

function clearElement(element) {
  element.replaceChildren()
}

function setButtonLoading(button, label) {
  clearElement(button)
  button.append(makeElement("span", "spinner"), document.createTextNode(` ${label}`))
}

const POLLING_STATES  = ["processing", "revising", "executing"]
const TERMINAL_STATES = ["complete", "failed", "cancelled"]
const POLL_INTERVAL_MS = 1500

let pollTimer    = null
let currentState = null
let sessionData  = null
let lastRenderFingerprint = null
let previousStatus = null
let revisionUpdatedTimer = null

// ── Panel management ──────────────────────────────────────────────────────────

const PANELS = [
  "processing", "clarify", "irm", "queue", "progress", "complete", "failed"
]

function showPanel(name) {
  PANELS.forEach(p => {
    const el = document.getElementById(`panel-${p}`)
    if (el) el.classList.add("hidden")
  })
  const target = document.getElementById(`panel-${name}`)
  if (target) target.classList.remove("hidden")
}

// ── Polling ───────────────────────────────────────────────────────────────────

function startPolling() {
  stopPolling()
  pollTimer = setInterval(fetchStatus, POLL_INTERVAL_MS)
}

function stopPolling() {
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null }
}

function sessionRenderFingerprint(data) {
  const irm = data.irm || {}
  const report = data.execution_report || {}
  const tasks = primaryTasksForSession(data, irm)
  return JSON.stringify({
    status: data.status,
    revision_count: data.revision_count ?? 0,
    intent_id: data.intent_id || irm.intent_id || "",
    irm_action: irm.action || "",
    task_count: tasks.length,
    task_statuses: tasks.map(t => `${t.task_id || ""}:${t.task_status || ""}`),
    wildcard: (data.path_metadata || [])
      .filter(r => r.is_wildcard)
      .map(r => `${r.path}:${r.total_count}`),
    queue_len: (data.execution_queue || []).length,
    report_error: report.error || "",
    failed_task: report.failed_task || "",
  })
}

function shouldRenderStatus(data) {
  const fingerprint = sessionRenderFingerprint(data)
  if (fingerprint !== lastRenderFingerprint) {
    lastRenderFingerprint = fingerprint
    return true
  }
  return false
}

async function fetchStatus() {
  try {
    const data = await API.getStatus(SESSION_ID)
    sessionData = data
    if (shouldRenderStatus(data)) {
      currentState = data.status
      render(data)
    }
  } catch (err) {
    if (err.status === 404) {
      stopPolling()
      showPanel("failed")
      document.getElementById("failed-msg").textContent =
        "Session expired or not found. Please start a new intent."
    }
  }
}

// ── Main render dispatcher ────────────────────────────────────────────────────

function render(data) {
  const showRevisionUpdated =
    previousStatus === "revising" && data.status === "irm_ready"

  lastRenderFingerprint = sessionRenderFingerprint(data)
  if (TERMINAL_STATES.includes(data.status)) stopPolling()

  switch (data.status) {
    case "processing": renderProcessing("Analysing your intent..."); break
    case "revising":   renderProcessing("Revising intent model..."); break
    case "clarifying": renderClarify(data); break
    case "irm_ready":  renderIRM(data, showRevisionUpdated); break
    case "queue_ready":
    case "irm_approved": renderQueue(data); break
    case "executing":  renderProgress(data); break
    case "pending_rollback": renderRollback(data); break
    case "complete":   renderComplete(data); break
    case "failed":     renderFailed(data); break
    default:           renderProcessing("Processing..."); break
  }

  previousStatus = data.status
}

// ── Render: Processing ────────────────────────────────────────────────────────

function renderProcessing(msg) {
  document.getElementById("processing-msg").textContent = msg
  showPanel("processing")
  startPolling()
}

// ── Render: Clarification ─────────────────────────────────────────────────────

function isPartialExclusionMessage(msg) {
  if (typeof msg !== "string" || !msg.trim()) return false
  const lower = msg.toLowerCase()
  return (
    lower.includes("out of scope")
    || lower.includes("not possible")
    || lower.includes("cannot be implemented")
    || lower.includes("impossible")
  )
}

function renderClarify(data) {
  showPanel("clarify")
  stopPolling()

  const partial = Boolean(data.is_partially_satisfied)
  const satEl = document.getElementById("clarify-satisfaction")
  const introEl = document.getElementById("clarify-intro")
  const satMsg = data.satisfaction_message
  if (partial && typeof satMsg === "string" && satMsg.trim()) {
    const exclusion = isPartialExclusionMessage(satMsg)
    satEl.textContent = (exclusion ? "Cannot be implemented: " : "Info: ") + satMsg.trim()
    satEl.classList.remove("hidden")
    introEl.textContent = exclusion
      ? "Some requirements are outside scope or technically impossible. Type your answer below to proceed, or click No thanks to cancel:"
      : "Type your answer below to proceed, or click No thanks to cancel:"
  } else {
    satEl.textContent = ""
    satEl.classList.add("hidden")
    introEl.textContent = "The system needs more information:"
  }

  const q = data.clarification_question
  document.getElementById("clarify-question").textContent =
    (typeof q === "string" && q.trim()) ? q.trim() : "Please provide more details."
  document.getElementById("clarify-round").textContent =
    `Round ${data.clarification_round ?? 1} of 5`

  const understoodEl = document.getElementById("clarify-understood")
  const ui = data.understood_intent
  if (typeof ui === "string" && ui.trim()) {
    understoodEl.textContent = "Current interpretation: " + ui.trim()
    understoodEl.classList.remove("hidden")
  } else {
    understoodEl.textContent = ""
    understoodEl.classList.add("hidden")
  }

  const input  = document.getElementById("clarify-input")
  const btn    = document.getElementById("clarify-submit")
  const declineBtn = document.getElementById("clarify-decline")
  const errEl  = document.getElementById("clarify-error")

  input.value = ""
  input.focus()
  btn.disabled = false
  btn.textContent = "Submit Answer"
  errEl.classList.add("hidden")

  if (partial && declineBtn) {
    declineBtn.classList.remove("hidden")
    btn.classList.remove("full-width")
  } else {
    if (declineBtn) declineBtn.classList.add("hidden")
    btn.classList.add("full-width")
  }

  async function submitAnswer(answer) {
    if (!answer) return
    btn.disabled = true
    if (declineBtn) declineBtn.disabled = true
    setButtonLoading(btn, "Submitting...")
    errEl.classList.add("hidden")
    try {
      await API.submitClarification(SESSION_ID, answer)
      renderProcessing("Continuing analysis...")
      startPolling()
      setTimeout(fetchStatus, 400)
      setTimeout(fetchStatus, 900)
    } catch (err) {
      errEl.textContent = err.message
      errEl.classList.remove("hidden")
      btn.disabled = false
      if (declineBtn) declineBtn.disabled = false
      btn.textContent = "Submit Answer"
    }
  }

  // Remove old listeners, add new ones
  btn.replaceWith(btn.cloneNode(true))
  if (declineBtn) declineBtn.replaceWith(declineBtn.cloneNode(true))
  const newBtn = document.getElementById("clarify-submit")
  const newDecline = document.getElementById("clarify-decline")

  newBtn.addEventListener("click", () => submitAnswer(input.value.trim()))
  if (newDecline) {
    newDecline.addEventListener("click", () =>
      submitAnswer("No, do not proceed with any remaining requirements.")
    )
  }
}

// ── Render: IRM Review ────────────────────────────────────────────────────────

function hideRevisionUpdatedNotice() {
  const notice = document.getElementById("irm-revision-updated")
  if (notice) notice.classList.add("hidden")
  if (revisionUpdatedTimer) {
    clearTimeout(revisionUpdatedTimer)
    revisionUpdatedTimer = null
  }
}

function showRevisionUpdatedNotice() {
  const notice = document.getElementById("irm-revision-updated")
  if (!notice) return
  notice.classList.remove("hidden")
  if (revisionUpdatedTimer) clearTimeout(revisionUpdatedTimer)
  revisionUpdatedTimer = setTimeout(hideRevisionUpdatedNotice, 5000)
}

function resetIrmRevisionControls(revisionCount, { clearFeedback = true } = {}) {
  hideRevisionUpdatedNotice()

  const feedbackSubmit = document.getElementById("irm-feedback-submit")
  if (feedbackSubmit) {
    feedbackSubmit.textContent = "Submit Feedback"
    feedbackSubmit.disabled = revisionCount >= 3
  }

  const feedback = document.getElementById("irm-feedback")
  if (feedback && clearFeedback) feedback.value = ""

  const revisionPanel = document.getElementById("irm-revision-panel")
  const actionsPanel = document.getElementById("irm-actions")
  if (revisionPanel) revisionPanel.classList.add("hidden")
  if (actionsPanel) actionsPanel.classList.remove("hidden")
}

function renderIRM(data, showRevisionUpdated = false) {
  showPanel("irm")
  stopPolling()

  const irm           = data.irm || {}
  const revisionCount = data.revision_count || 0

  resetIrmRevisionControls(revisionCount)

  if (showRevisionUpdated) showRevisionUpdatedNotice()

  // Revision badge
  const badge = document.getElementById("irm-revision-badge")
  if (revisionCount > 0) {
    badge.textContent = `Revision ${revisionCount} of 3`
    badge.classList.remove("hidden")
  } else {
    badge.classList.add("hidden")
  }

  const wildcardBanner = document.getElementById("wildcard-warning")
  const wildcardMsg    = document.getElementById("wildcard-msg")
  const wildcardList   = document.getElementById("wildcard-file-list")
  const wildcardRecs   = (data.path_metadata || []).filter(r => r.is_wildcard)
  if (wildcardBanner && wildcardMsg && wildcardList) {
    if (wildcardRecs.length > 0) {
      clearElement(wildcardMsg)
      wildcardRecs.forEach((rec, index) => {
        const total = rec.total_count || 0
        const covered = rec.files_covered || []
        if (index > 0) wildcardMsg.appendChild(document.createTextNode(" "))
        wildcardMsg.appendChild(document.createTextNode("Pattern "))
        wildcardMsg.appendChild(makeElement("code", "", rec.path || ""))
        let message = ` matched ${total} file(s).`
        if (total > covered.length) {
          message += ` Only the first ${covered.length} are authorized;`
          message += ` ${total - covered.length} additional match(es) are out of scope.`
        }
        wildcardMsg.appendChild(document.createTextNode(message))
      })
      clearElement(wildcardList)
      wildcardRecs.forEach(rec => {
        ;(rec.files_covered || []).forEach(file => {
          wildcardList.appendChild(makeElement("li", "", file))
        })
      })
      wildcardBanner.classList.remove("hidden")
    } else {
      wildcardMsg.textContent = ""
      clearElement(wildcardList)
      wildcardBanner.classList.add("hidden")
    }
  }

  // Summary grid
  const primaryTasks = primaryTasksForSession(data, irm)
  const grid = document.getElementById("irm-summary-grid")
  renderSummary(grid, [
    ["Action", badgeElement(irm.action, "accent")],
    ["Status", badgeElement(irm.intent_status, "default")],
    ["Owner", irm.owner || "—"],
    ["Scope", scopeElement(irm.scope)],
    ["Tasks", `${primaryTasks.length} primary task(s)`],
    ["Conditions", formatConditionsSummary(irm.conditions)],
  ])

  // Task list
  const tasksById = Object.fromEntries(
    collectAllTasksFromIrm(irm).map(t => [t.task_id, t]).filter(([id]) => id)
  )
  renderTaskList(document.getElementById("irm-task-list"), primaryTasks, taskItemElement, true, tasksById)

  // Full JSON tree
  const tree = document.getElementById("irm-tree")
  clearElement(tree)
  tree.appendChild(buildTree(irm))

  // Tab switching
  document.querySelectorAll(".tab").forEach(tab => {
    tab.onclick = () => {
      document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"))
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"))
      tab.classList.add("active")
      document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active")
    }
  })

  // Revision limit note
  document.getElementById("irm-revision-limit-note").textContent =
    `${3 - revisionCount} revision(s) remaining.`

  const errEl = document.getElementById("irm-error")
  errEl.classList.add("hidden")

  // Wire approve button
  const approveBtn = document.getElementById("irm-approve")
  approveBtn.replaceWith(approveBtn.cloneNode(true))
  document.getElementById("irm-approve").addEventListener("click", async () => {
    const btn = document.getElementById("irm-approve")
    btn.disabled = true
    setButtonLoading(btn, "Executing...")
    errEl.classList.add("hidden")
    try {
      const res = await API.approveIRM(SESSION_ID, true)
      sessionData = { ...sessionData, ...res }
      currentState = res.status
      render(sessionData)
    } catch (err) {
      errEl.textContent = err.message
      errEl.classList.remove("hidden")
      btn.disabled = false
      btn.textContent = "✓ Approve & Execute"
    }
  })

  // Wire revision toggle
  document.getElementById("irm-revise-toggle").onclick = () => {
    hideRevisionUpdatedNotice()
    document.getElementById("irm-revision-panel").classList.remove("hidden")
    document.getElementById("irm-actions").classList.add("hidden")
  }
  document.getElementById("irm-revision-cancel").onclick = () => {
    hideRevisionUpdatedNotice()
    document.getElementById("irm-revision-panel").classList.add("hidden")
    document.getElementById("irm-actions").classList.remove("hidden")
  }

  // Wire feedback submit
  const feedbackSubmit = document.getElementById("irm-feedback-submit")
  feedbackSubmit.replaceWith(feedbackSubmit.cloneNode(true))
  document.getElementById("irm-feedback-submit").addEventListener("click", async () => {
    const feedback = document.getElementById("irm-feedback").value.trim()
    if (!feedback) return
    const btn = document.getElementById("irm-feedback-submit")
    btn.disabled = true
    setButtonLoading(btn, "Submitting...")
    errEl.classList.add("hidden")
    try {
      const res = await API.approveIRM(SESSION_ID, false, feedback)
      sessionData = { ...sessionData, ...res }
      currentState = res.status
      render(sessionData)
    } catch (err) {
      errEl.textContent = err.message
      errEl.classList.remove("hidden")
      btn.disabled = false
      btn.textContent = "Submit Feedback"
    }
  })
}

// ── Render: Execution Queue ───────────────────────────────────────────────────

function renderQueue(data) {
  showPanel("queue")
  stopPolling()

  const queue = data.execution_queue || []
  document.getElementById("queue-count").textContent =
    `${queue.length} task(s) will be executed in this order.`

  // Irreversible warning
  const irreversible = queue.filter(t => !t.rollback_tool_id)
  const banner = document.getElementById("queue-irreversible-banner")
  if (irreversible.length > 0) {
    banner.textContent =
      `⚠ Warning: ${irreversible.length} task(s) cannot be undone: ` +
      irreversible.map(t => t.tool_id).join(", ")
    banner.classList.remove("hidden")
  } else {
    banner.classList.add("hidden")
  }

  renderTaskList(document.getElementById("queue-task-list"), queue, taskItemElement, true)

  const errEl = document.getElementById("queue-error")
  errEl.classList.add("hidden")

  document.getElementById("queue-approve").replaceWith(
    document.getElementById("queue-approve").cloneNode(true)
  )
  document.getElementById("queue-approve").addEventListener("click", async () => {
    const btn = document.getElementById("queue-approve")
    btn.disabled = true
    setButtonLoading(btn, "Starting...")
    errEl.classList.add("hidden")
    try {
      await API.approveQueue(SESSION_ID, true)
      renderProcessing("Executing tasks...")
      startPolling()
    } catch (err) {
      errEl.textContent = err.message
      errEl.classList.remove("hidden")
      btn.disabled = false
      btn.textContent = "Approve & Execute"
    }
  })

  document.getElementById("queue-cancel").onclick = () => {
    API.approveQueue(SESSION_ID, false).then(() => {
      window.location.href = "/"
    }).catch(() => { window.location.href = "/" })
  }
}

function renderRollback(data) {
  showPanel("queue")
  stopPolling()

  const plan = data.rollback_plan || []
  const report = data.execution_report || {}
  document.getElementById("queue-count").textContent =
    `Execution failed. ${plan.length} rollback task(s) proposed.`

  const banner = document.getElementById("queue-irreversible-banner")
  banner.textContent = report.error || "Task execution failed."
  banner.classList.remove("hidden")

  renderTaskList(document.getElementById("queue-task-list"), plan, taskItemElement, true)

  const errEl = document.getElementById("queue-error")
  errEl.classList.add("hidden")

  document.getElementById("queue-approve").replaceWith(
    document.getElementById("queue-approve").cloneNode(true)
  )
  const approveBtn = document.getElementById("queue-approve")
  approveBtn.textContent = "Approve Rollback"
  approveBtn.addEventListener("click", async () => {
    approveBtn.disabled = true
    setButtonLoading(approveBtn, "Rolling back...")
    errEl.classList.add("hidden")
    try {
      await API.approveRollback(SESSION_ID, true)
      renderProcessing("Finalizing...")
      startPolling()
    } catch (err) {
      errEl.textContent = err.message
      errEl.classList.remove("hidden")
      approveBtn.disabled = false
      approveBtn.textContent = "Approve Rollback"
    }
  })

  document.getElementById("queue-cancel").onclick = async () => {
    try {
      await API.approveRollback(SESSION_ID, false)
    } catch (_) { /* ignore */ }
    renderFailed(data)
  }
}

// ── Render: Execution Progress ────────────────────────────────────────────────

function renderProgress(data) {
  showPanel("progress")
  startPolling()

  const irm = data.irm || {}
  const allTasks = primaryTasksForSession(data, irm)

  renderTaskList(document.getElementById("progress-task-list"), allTasks, taskProgressElement)
}

// ── Render: Complete ──────────────────────────────────────────────────────────

function renderComplete(data) {
  showPanel("complete")
  stopPolling()

  const report = data.execution_report || {}
  const completionType = report.completion_type || data.completion_type || "executed"
  const count  = (report.completed_tasks || []).length
  const irm = data.display_irm || data.irm || {}
  const titleEl = document.getElementById("complete-title")
  const logsBtn = document.getElementById("complete-logs-btn")

  if (completionType === "unsatisfiable") {
    titleEl.textContent = "Request Not Actionable"
    titleEl.style.color = "var(--warning)"
    document.getElementById("complete-msg").textContent =
      report.message || report.satisfaction_message ||
      "This request is out of scope or technically impossible on Linux."
    renderSummary(document.getElementById("complete-summary"), [
      ["Intent ID", makeElement("span", "mono", `${(irm.intent_id || data.intent_id || "").slice(0,16)}…`)],
      ["Status", badgeElement("not actionable", "warning")],
      ["Original intent", makeElement("span", "muted", (irm.metadata && irm.metadata.raw_intent_in_NL) || "")],
    ])
    logsBtn.classList.add("hidden")
    return
  }

  if (completionType === "already_satisfied") {
    titleEl.textContent = "✓ Intent Already Satisfied"
    titleEl.style.color = "var(--accent)"
    document.getElementById("complete-msg").textContent =
      report.message || report.satisfaction_message ||
      "The intent requirements are already fully satisfied. No deployment was needed."
    renderSummary(document.getElementById("complete-summary"), [
      ["Intent ID", makeElement("span", "mono", `${(irm.intent_id || data.intent_id || "").slice(0,16)}…`)],
      ["Deployment", badgeElement("not deployed", "default")],
      ["Tasks", "0 — already satisfied"],
      ["Original intent", makeElement("span", "muted", (irm.metadata && irm.metadata.raw_intent_in_NL) || "")],
    ])
    logsBtn.classList.add("hidden")
    return
  }

  if (completionType === "user_cancelled") {
    titleEl.textContent = "Request Cancelled"
    titleEl.style.color = "var(--muted)"
    document.getElementById("complete-msg").textContent =
      report.message || "You chose not to implement the remaining requirements."
    renderSummary(document.getElementById("complete-summary"), [
      ["Intent ID", makeElement("span", "mono", `${(irm.intent_id || data.intent_id || "").slice(0,16)}…`)],
      ["Status", badgeElement("cancelled", "default")],
    ])
    logsBtn.classList.add("hidden")
    return
  }

  titleEl.textContent = "✓ Intent Active"
  titleEl.style.color = "var(--success)"
  logsBtn.classList.remove("hidden")
  document.getElementById("complete-msg").textContent =
    report.message || `All ${count} task(s) completed successfully. The access control intent is now active.`

  renderSummary(document.getElementById("complete-summary"), [
    ["Intent ID", makeElement("span", "mono", `${(irm.intent_id || "").slice(0,16)}…`)],
    ["Tasks completed", count],
    ["Status", badgeElement("active", "success")],
    ["Action", badgeElement(irm.action, "accent")],
  ])

  logsBtn.onclick = async () => {
    const panel = document.getElementById("complete-logs-panel")
    if (!panel.classList.contains("hidden")) { panel.classList.add("hidden"); return }
    const logs = await API.getExecutionLogs(irm.intent_id)
    renderLogs(document.getElementById("complete-logs-list"), logs)
    panel.classList.remove("hidden")
  }
}

// ── Render: Failed ────────────────────────────────────────────────────────────

function renderFailed(data) {
  showPanel("failed")
  stopPolling()

  const report = data.execution_report || {}
  document.getElementById("failed-msg").textContent =
    `Task '${report.failed_task || "unknown"}' failed: ${report.error || "Unknown error"}`

  const rollbackEl = document.getElementById("failed-rollback-info")
  const manual     = report.requires_manual_intervention || []
  clearElement(rollbackEl)
  if (manual.length > 0) {
    const alert = makeElement("div", "alert alert-error")
    alert.append(
      makeElement("strong", "", "Manual intervention required"),
      document.createElement("br"),
      document.createTextNode("The following tasks could not be rolled back automatically:"),
      document.createElement("br"),
      makeElement("span", "mono", manual.join(", ")),
    )
    rollbackEl.appendChild(alert)
  } else if (report.rollback_succeeded) {
    rollbackEl.appendChild(makeElement(
      "div",
      "alert alert-success",
      "All previously applied changes have been rolled back.",
    ))
  }

  const irm = data.irm || {}
  const allTasks = primaryTasksForSession(data, irm)
  renderTaskList(document.getElementById("failed-task-list"), allTasks, taskProgressElement)

  document.getElementById("failed-logs-btn").onclick = async () => {
    const panel = document.getElementById("failed-logs-panel")
    if (!panel.classList.contains("hidden")) { panel.classList.add("hidden"); return }
    const logs = await API.getExecutionLogs(irm.intent_id)
    renderLogs(panel, logs)
    panel.classList.remove("hidden")
  }
}

// ── DOM Builders ──────────────────────────────────────────────────────────────

function badgeElement(text, variant = "default") {
  const safeVariant = ["default", "accent", "success", "error", "warning"].includes(variant)
    ? variant
    : "default"
  return makeElement("span", `badge badge-${safeVariant}`, text == null ? "" : text)
}

function summaryItemElement(key, value) {
  const item = makeElement("div", "summary-item")
  item.appendChild(makeElement("div", "summary-key", key))
  const valueElement = makeElement("div", "summary-val")
  if (value instanceof Node) valueElement.appendChild(value)
  else valueElement.textContent = String(value == null ? "" : value)
  item.appendChild(valueElement)
  return item
}

function renderSummary(target, entries) {
  clearElement(target)
  entries.forEach(([key, value]) => target.appendChild(summaryItemElement(key, value)))
}

function countConditionRules(conditions) {
  if (!conditions || typeof conditions !== "object") return 0
  const rules = conditions.rules || []
  let count = 0
  for (const rule of rules) {
    if (rule && typeof rule === "object" && "combiner" in rule && "rules" in rule) {
      count += countConditionRules(rule)
    } else {
      count += 1
    }
  }
  return count
}

function formatConditionsSummary(conditions) {
  const count = countConditionRules(conditions)
  if (count === 0) return "None"
  const combiner = (conditions && conditions.combiner) || "AND"
  return `${combiner} (${count} rule${count === 1 ? "" : "s"})`
}

function scopeElement(scope) {
  if (!scope || scope.length === 0) return document.createTextNode("—")
  const fragment = document.createDocumentFragment()
  scope.forEach((entry, index) => {
    if (index > 0) fragment.appendChild(document.createElement("br"))
    fragment.appendChild(makeElement("span", "mono", `${entry.type || ""}: ${entry.value || ""}`))
  })
  return fragment
}

/** Primary tasks on root and nested sub_intents (same order as IRM.get_all_tasks_flat). */
function collectPrimaryTasksFromIrm(irm) {
  if (!irm || typeof irm !== "object") return []
  const out = []
  for (const t of (irm.associated_tasks || [])) {
    if ((t.task_type || "primary") === "primary") out.push(t)
  }
  for (const sub of (irm.sub_intents || [])) {
    if (sub && typeof sub === "object") out.push(...collectPrimaryTasksFromIrm(sub))
  }
  return out
}

/** All tasks on root and nested sub_intents (primary + rollback). */
function collectAllTasksFromIrm(irm) {
  if (!irm || typeof irm !== "object") return []
  const out = []
  for (const t of (irm.associated_tasks || [])) {
    out.push(t)
  }
  for (const sub of (irm.sub_intents || [])) {
    if (sub && typeof sub === "object") out.push(...collectAllTasksFromIrm(sub))
  }
  return out
}

/** Prefer server-computed list (matches execution queue); fallback for older APIs. */
function primaryTasksForSession(data, irm) {
  if (data && Array.isArray(data.irm_primary_tasks)) return data.irm_primary_tasks
  return collectPrimaryTasksFromIrm(irm || {})
}

function rollbackLineElement(task, tasksById) {
  let rbTool = task.rollback_tool_id
  let rbArgs = task.rollback_arguments
  if ((!rbTool || !rbArgs?.length) && task.rollback_tasks?.length && tasksById) {
    for (const rbId of task.rollback_tasks) {
      const rb = tasksById[rbId]
      if (rb && (rb.task_type || "primary") === "rollback") {
        rbTool = rb.tool || rb.tool_id
        rbArgs = rb.arguments || []
        break
      }
    }
  }
  if (rbTool && rbArgs?.length) {
    const rbText = [rbTool, ...rbArgs].join(" ")
    return makeElement("div", "task-rollback", `↩ rollback: ${rbText}`)
  }
  const warning = makeElement(
    "div",
    "task-rollback",
    task.rollback_tasks?.length ? "↩ rollback: unresolved" : "↩ no rollback (irreversible)",
  )
  warning.style.color = "var(--warning)"
  return warning
}

function taskItemElement(step, task, showArgs, tasksById) {
  const tool = task.tool || task.tool_id || "—"
  const args = (task.arguments || []).join(" ")
  const item = makeElement("div", "task-item")
  item.appendChild(makeElement("div", "task-step", step))
  const body = makeElement("div", "task-body")
  body.appendChild(makeElement("div", "task-tool", tool))
  if (showArgs) body.appendChild(makeElement("div", "task-args", args))
  body.appendChild(rollbackLineElement(task, tasksById))
  item.appendChild(body)
  return item
}

function taskProgressElement(step, task) {
  const status = task.task_status || "pending"
  const tool   = task.tool || task.tool_id || "—"
  const args   = (task.arguments || []).join(" ")
  const stepClass = status === "success" ? "success"
                  : status === "failure" ? "error"
                  : (status === "executing" || status === "running") ? "running" : ""
  const item = makeElement("div", "task-item")
  const stepElement = makeElement("div", `task-step ${stepClass}`.trim())
  if (status === "executing" || status === "running") {
    const spinner = makeElement("span", "spinner")
    spinner.style.width = "14px"
    spinner.style.height = "14px"
    spinner.style.borderWidth = "2px"
    stepElement.appendChild(spinner)
  } else {
    stepElement.textContent = status === "success" ? "✓" : status === "failure" ? "✗" : step
  }
  const body = makeElement("div", "task-body")
  body.append(makeElement("div", "task-tool", tool), makeElement("div", "task-args", args))
  const statusBadge = makeElement("div", "task-status-badge")
  statusBadge.appendChild(badgeElement(status, statusVariant(status)))
  item.append(stepElement, body, statusBadge)
  return item
}

function statusVariant(s) {
  return s === "success" ? "success" : s === "failure" ? "error" : "default"
}

function renderTaskList(target, tasks, builder, ...extraArgs) {
  clearElement(target)
  tasks.forEach((task, index) => {
    target.appendChild(builder(index + 1, task, ...extraArgs))
  })
}

function renderLogs(target, logs) {
  clearElement(target)
  if (!logs || logs.length === 0) {
    target.appendChild(makeElement("p", "muted", "No execution logs found."))
    return
  }
  logs.forEach(log => {
    const item = makeElement("div", "task-item")
    item.style.marginBottom = "0.4rem"
    const body = makeElement("div", "task-body")
    const header = makeElement("div", "flex-between")
    header.append(
      makeElement("span", "task-tool", log.tool_id || "—"),
      badgeElement(log.success ? "success" : "failure", log.success ? "success" : "error"),
    )
    body.appendChild(header)
    if (log.stdout) body.appendChild(makeElement("div", "task-args mt-sm", String(log.stdout).slice(0, 200)))
    if (log.error) {
      const error = makeElement("div", "task-args mt-sm", log.error)
      error.style.color = "var(--error)"
      body.appendChild(error)
    }
    item.appendChild(body)
    target.appendChild(item)
  })
}

// ── JSON Tree Builder ─────────────────────────────────────────────────────────
// Builds a DOM tree without HTML parsing sinks.
// Nested objects used to default to display:none past depth 1, which hid sub_intents / tasks.

function buildTree(data, depth = 0) {
  if (data === null) {
    const s = document.createElement("span")
    s.className = "irm-null"; s.textContent = "null"; return s
  }
  if (typeof data === "boolean") {
    const s = document.createElement("span")
    s.className = "irm-bool"; s.textContent = data.toString(); return s
  }
  if (typeof data === "number") {
    const s = document.createElement("span")
    s.className = "irm-num"; s.textContent = data; return s
  }
  if (typeof data === "string") {
    const s = document.createElement("span")
    s.className = "irm-str"; s.textContent = `"${data}"`; return s
  }
  if (Array.isArray(data)) {
    const ul = document.createElement("ul")
    data.forEach((item, i) => {
      const li  = document.createElement("li")
      const key = document.createElement("span")
      key.className = "irm-key"
      key.textContent = `[${i}]: `
      key.title = "Click to expand or collapse this branch"
      key.addEventListener("click", (ev) => {
        ev.stopPropagation()
        const childUl = li.querySelector(":scope > ul")
        if (childUl) {
          childUl.style.display = childUl.style.display === "none" ? "" : "none"
        }
      })
      li.appendChild(key)
      li.appendChild(buildTree(item, depth + 1))
      ul.appendChild(li)
    })
    return ul
  }
  if (typeof data === "object") {
    const ul = document.createElement("ul")
    Object.entries(data).forEach(([k, v]) => {
      const li  = document.createElement("li")
      const key = document.createElement("span")
      key.className = "irm-key"
      key.textContent = `${k}: `
      key.title = "Click to expand or collapse this branch"
      key.addEventListener("click", (ev) => {
        ev.stopPropagation()
        const childUl = li.querySelector(":scope > ul")
        if (childUl) {
          childUl.style.display = childUl.style.display === "none" ? "" : "none"
        }
      })
      li.appendChild(key)
      li.appendChild(buildTree(v, depth + 1))
      ul.appendChild(li)
    })
    return ul
  }
  const s = document.createElement("span"); s.textContent = String(data); return s
}

// ── Initialise ────────────────────────────────────────────────────────────────

;(async () => {
  // Immediately fetch status and render — do not wait for first poll interval
  try {
    const data = await API.getStatus(SESSION_ID)
    sessionData  = data
    currentState = data.status
    render(data)
    if (POLLING_STATES.includes(data.status)) {
      setTimeout(fetchStatus, 400)
      setTimeout(fetchStatus, 900)
    }
  } catch (err) {
    showPanel("failed")
    document.getElementById("failed-msg").textContent =
      "Could not load session. " + (err.message || "")
  }
})()
