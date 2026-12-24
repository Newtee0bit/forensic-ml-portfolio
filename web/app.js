(function () {
  "use strict";

  // Accessible project tabs
  const tabButtons = Array.from(document.querySelectorAll('[role="tab"]'));
  const tabPanels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function activateTab(targetBtn) {
    tabButtons.forEach((btn) => {
      const selected = btn === targetBtn;
      btn.classList.toggle("is-active", selected);
      btn.setAttribute("aria-selected", selected ? "true" : "false");
      btn.tabIndex = selected ? 0 : -1;
    });
    tabPanels.forEach((panel) => {
      const match = panel.id === targetBtn.getAttribute("aria-controls");
      panel.classList.toggle("is-active", match);
      panel.hidden = !match;
    });
  }

  tabButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateTab(btn));
    btn.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
      event.preventDefault();
      const nextIdx = event.key === "ArrowRight"
        ? (idx + 1) % tabButtons.length
        : (idx - 1 + tabButtons.length) % tabButtons.length;
      activateTab(tabButtons[nextIdx]);
      tabButtons[nextIdx].focus();
    });
  });

  // Live Gradio Demo connector (strictly allows http/https URLs only)
  const urlInput = document.getElementById("gradio-url");
  const connectBtn = document.getElementById("connect-btn");
  const disconnectBtn = document.getElementById("disconnect-btn");
  const statusEl = document.getElementById("demo-status");
  const placeholder = document.getElementById("demo-placeholder");
  const frame = document.getElementById("gradio-frame");

  function setStatus(message, kind) {
    statusEl.textContent = message;
    statusEl.classList.remove("is-error", "is-ok");
    if (kind) statusEl.classList.add(kind);
  }

  connectBtn.addEventListener("click", () => {
    const raw = (urlInput.value || "").trim();
    if (!raw) {
      setStatus("Enter an http:// or https:// URL pointing to your running Gradio app.", "is-error");
      return;
    }
    let parsed;
    try {
      parsed = new URL(raw);
    } catch {
      setStatus("Invalid URL format. Example: http://127.0.0.1:7860 or https://your-space.hf.space", "is-error");
      return;
    }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      setStatus("Blocked: only http:// and https:// URLs are allowed.", "is-error");
      return;
    }
    frame.src = parsed.href;
    frame.hidden = false;
    placeholder.hidden = true;
    setStatus("Requested embed from " + parsed.origin + ". If the frame stays blank, ensure the backend allows iframe embedding.", "is-ok");
  });

  disconnectBtn.addEventListener("click", () => {
    urlInput.value = "";
    frame.src = "about:blank";
    frame.hidden = true;
    placeholder.hidden = false;
    setStatus("Disconnected. Paste a Gradio URL to embed the live demo again.", "");
  });

  // Copy CLI snippet
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.getAttribute("data-copy-target"));
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.textContent.trim());
        const prev = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = prev; }, 1400);
      } catch {
        setStatus("Clipboard blocked by browser. Select and copy the command manually.", "is-error");
      }
    });
  });
})();
if (location.origin === "http://127.0.0.1:8765") {
  const el = id => document.getElementById(id);
  el("private-demo").hidden = false;
  const button = el("predict-photo"), status = el("prediction"), pin = el("pin");
  button.onclick = async () => {
    pin.style.display = "none";
    const file = el("street").files[0];
    if (!file || !["image/jpeg","image/png","image/webp"].includes(file.type) || file.size > 15000000) {
      status.textContent = "Choose a JPEG, PNG or WebP up to 15 MB.";
      return;
    }
    button.disabled = true;
    try {
      const image = await createImageBitmap(file);
      const scale = Math.min(1, 1280 / Math.max(image.width, image.height));
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(image.width * scale));
      canvas.height = Math.max(1, Math.round(image.height * scale));
      canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
      image.close();
      const body = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.94));
      status.textContent = "Starting Colab, loading CLIP and predicting. Please keep this page open.";
      const res = await fetch("/predict", {method:"POST", headers:{"X-Use-Colab":"yes"}, body});
      if (!res.ok) throw Error(String(res.status));
      const data = await res.json();
      status.textContent = data.summary.replace(/[*#`]/g,"").split("- Google Maps:")[0] + "CPU run finished.";
      if (data.url.startsWith("https://www.google.com/maps?q=")) {
        pin.href = data.url;
        pin.style.display = "inline-flex";
      }
    } catch (err) {
      status.textContent = "Prediction failed. Check the local server and Colab sessions. " + err.message;
    } finally {
      button.disabled = false;
    }
  };
}
