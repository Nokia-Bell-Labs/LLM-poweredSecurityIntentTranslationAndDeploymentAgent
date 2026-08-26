const intentInput = document.getElementById("intent-input")
const submitBtn = document.getElementById("submit-btn")
const errorBanner = document.getElementById("error-banner")

intentInput.addEventListener("input", () => {
  submitBtn.disabled = intentInput.value.trim() === ""
})

document.querySelectorAll(".chip").forEach(chip => {
  chip.addEventListener("click", () => {
    intentInput.value = chip.dataset.example
    submitBtn.disabled = false
    intentInput.focus()
  })
})

submitBtn.addEventListener("click", async () => {
  const intent = intentInput.value.trim()
  if (!intent) return

  submitBtn.disabled = true
  submitBtn.replaceChildren()
  const spinner = document.createElement("span")
  spinner.className = "spinner"
  submitBtn.append(spinner, " Starting...")
  errorBanner.classList.add("hidden")

  try {
    const data = await API.startIntent(intent, "user_01")
    window.location.href = `/session/${encodeURIComponent(data.session_id)}/`
  } catch (err) {
    errorBanner.textContent = err.message || "Failed to reach the server. Is Django running?"
    errorBanner.classList.remove("hidden")
    submitBtn.disabled = false
    submitBtn.textContent = "Analyse Intent"
  }
})
