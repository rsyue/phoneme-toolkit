/** Settings dialog for hardware info, PyPI update checks, and optional extras installs. */

import { checkForUpdates, fetchSettings, installSettingsPackages } from "./api.js";

function renderExtrasList(container, extras) {
  container.textContent = "";
  for (const extra of extras || []) {
    const row = document.createElement("label");
    row.className = "extra-option";

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = extra.id;
    checkbox.checked = Boolean(extra.installed);
    checkbox.disabled = Boolean(extra.installed);
    checkbox.dataset.installed = String(Boolean(extra.installed));
    checkbox.dataset.extraId = extra.id;

    const textWrap = document.createElement("span");
    textWrap.className = "extra-copy";

    const title = document.createElement("strong");
    title.textContent = `${extra.label}${extra.installed ? " (installed)" : ""}`;

    const desc = document.createElement("span");
    desc.className = "extra-desc";
    desc.textContent = `${extra.description} (${extra.download_size})`;

    textWrap.append(title, desc);
    row.append(checkbox, textWrap);
    container.append(row);
  }
}

/** Attach click handlers and live data loading to the Settings modal dialog. */
export function initSettingsDialog({ onStatus }) {
  const openBtn = document.getElementById("settings-btn");
  const dialog = document.getElementById("settings-dialog");
  const closeBtn = document.getElementById("settings-close-btn");
  const versionEl = document.getElementById("settings-version");
  const hardwareEl = document.getElementById("settings-hardware");
  const checkBtn = document.getElementById("check-updates-btn");
  const updateStatusEl = document.getElementById("update-status");
  const installUpdateBtn = document.getElementById("install-update-btn");
  const extrasListEl = document.getElementById("extras-list");
  const installExtrasBtn = document.getElementById("install-extras-btn");
  const installStatusEl = document.getElementById("settings-install-status");

  if (!openBtn || !dialog) return;

  let isBusy = false;

  function setBusy(busy) {
    isBusy = busy;
    checkBtn.disabled = busy;
    installUpdateBtn.disabled = busy;
    installExtrasBtn.disabled = busy;
    for (const cb of extrasListEl.querySelectorAll("input[type='checkbox']")) {
      cb.disabled = busy ? true : cb.dataset.installed === "true";
    }
  }

  function selectedExtras() {
    return Array.from(extrasListEl.querySelectorAll("input[type='checkbox']"))
      .filter((el) => el.checked && !el.disabled)
      .map((el) => el.value);
  }

  async function refreshSettings() {
    installStatusEl.textContent = "";
    installStatusEl.classList.remove("error");
    try {
      const data = await fetchSettings();
      versionEl.textContent = `v${data.version}`;
      hardwareEl.textContent = data.hardware?.startup_message || "Using cpu.";
      renderExtrasList(extrasListEl, data.extras);
    } catch (err) {
      installStatusEl.textContent = `Could not load settings: ${err.message}`;
      installStatusEl.classList.add("error");
    }
  }

  async function runInstall({ upgrade, extras }) {
    setBusy(true);
    installStatusEl.classList.remove("error");
    installStatusEl.textContent = upgrade
      ? "Installing update via uv pip..."
      : "Installing selected extras via uv pip...";
    try {
      const res = await installSettingsPackages({ upgrade, extras });
      installStatusEl.textContent = res.message;
      installStatusEl.classList.toggle("error", !res.ok);
      if (res.ok) {
        if (upgrade) installUpdateBtn.hidden = true;
        onStatus?.(res.message, false);
        await refreshSettings();
        installStatusEl.textContent = res.message;
        installStatusEl.classList.remove("error");
      }
    } catch (err) {
      installStatusEl.textContent = `Install failed: ${err.message}`;
      installStatusEl.classList.add("error");
    } finally {
      setBusy(false);
    }
  }

  openBtn.addEventListener("click", async () => {
    if (typeof dialog.showModal === "function") dialog.showModal();
    else dialog.setAttribute("open", "");
    if (isBusy) return;
    installUpdateBtn.hidden = true;
    updateStatusEl.textContent = "";
    updateStatusEl.classList.remove("error");
    await refreshSettings();
  });

  closeBtn.addEventListener("click", () => {
    if (typeof dialog.close === "function") dialog.close();
    else dialog.removeAttribute("open");
  });

  checkBtn.addEventListener("click", async () => {
    setBusy(true);
    updateStatusEl.textContent = "Checking PyPI for updates...";
    updateStatusEl.classList.remove("error");
    installUpdateBtn.hidden = true;
    try {
      const res = await checkForUpdates();
      if (res.update_available) {
        updateStatusEl.textContent = `Update available: v${res.latest_version} (current: v${res.current_version}).`;
        installUpdateBtn.textContent = `Install v${res.latest_version}`;
        installUpdateBtn.hidden = false;
      } else {
        updateStatusEl.textContent = `You are up to date (v${res.current_version}).`;
      }
    } catch (err) {
      updateStatusEl.textContent = err.message;
      updateStatusEl.classList.add("error");
    } finally {
      setBusy(false);
    }
  });

  installUpdateBtn.addEventListener("click", () => runInstall({ upgrade: true, extras: [] }));
  installExtrasBtn.addEventListener("click", () => {
    const extras = selectedExtras();
    if (!extras.length) {
      installStatusEl.textContent = "Select at least one uninstalled extra first.";
      installStatusEl.classList.remove("error");
      return undefined;
    }
    return runInstall({ upgrade: false, extras });
  });
}
