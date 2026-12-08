"use strict";

const $ = (id) => document.getElementById(id);
const labels = {
  answered: "Réponse documentée",
  insufficient_evidence: "Informations insuffisantes",
  needs_clarification: "Précision requise",
  awaiting_approval: "Brouillon à valider",
  ticket_created: "Ticket créé",
  read_complete: "Résultats de maintenance",
  rejected: "Brouillon rejeté",
  access_denied: "Accès refusé",
  citation_rejected: "Source à vérifier",
  invalid_input: "Vérifiez les informations saisies",
};
let account = null;
let busy = false;
let previewUrl = null;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function button(text, action, className = "secondary") {
  const control = element("button", text, className);
  control.type = "button";
  control.addEventListener("click", action);
  return control;
}

async function api(path, data) {
  const options = data === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data),
  };
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(result.message || labels[result.status] || "Le service est indisponible.");
    error.status = response.status;
    throw error;
  }
  return result;
}

function status(message) {
  $("status-text").textContent = message;
  $("status-text").hidden = !message;
}

function closeSource() {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  $("source").hidden = true;
  $("source").replaceChildren();
}

function showAccount(data) {
  account = data;
  $("login-view").hidden = Boolean(data);
  $("workspace").hidden = !data;
  $("logout").hidden = !data;
  $("result").hidden = true;
  $("result").replaceChildren();
  $("ask-form").reset();
  $("ticket-form").reset();
  closeSource();
  status("");
  if (!data) {
    $("login-form").reset();
    return;
  }
  $("account").textContent = data.actor + " · " + data.equipment;
  $("connection").textContent =
    (data.provider === "groq" ? "Groq API" : "Ollama local") + " · " +
    (data.mode === "live" ? "Recherche en direct" : "Exemples enregistrés");
  $("equipment").value = data.equipment;
  $("ticket-form").hidden = !data.can_write;
  $("read-only").hidden = data.can_write;
  $("visual-inputs").hidden = data.mode !== "live";
  $("examples").replaceChildren(...data.examples.map((item) => button(item.question, () => {
    const form = $("ask-form").elements;
    form.question.value = item.question;
    form.visual_hint.value = item.visual_hint;
    form.question.focus();
  })));
  if (data.pending) renderResult(data.pending);
  refreshMetrics();
}

async function refreshMetrics() {
  try {
    const metrics = await api("/api/metrics");
    if (!account) return;
    const entries = [
      ["Requêtes", metrics.requests], ["Accès refusés", metrics.denied],
      ["Erreurs", metrics.errors], ["Latence p95", metrics.p95_ms + " ms"],
    ];
    $("metrics").replaceChildren(...entries.map(([name, value]) => {
      const entry = element("div");
      entry.append(element("dt", name), element("dd", value));
      return entry;
    }));
  } catch (error) {
    if (error.status === 401) showAccount(null);
  }
}

async function openCitation(reference) {
  status("Ouverture de la source…");
  try {
    const response = await fetch("/api/citation?ref=" + encodeURIComponent(reference));
    if (!response.ok) throw new Error((await response.json()).message);
    closeSource();
    const panel = $("source");
    panel.append(element("h2", "Source · " + reference));
    if (response.headers.get("content-type").startsWith("image/")) {
      previewUrl = URL.createObjectURL(await response.blob());
      const image = element("img");
      image.src = previewUrl;
      image.alt = "Schéma extrait du manuel SAN-LAB 2000";
      panel.append(image);
    } else {
      const result = await response.json();
      panel.append(element("pre", result.text));
    }
    panel.hidden = false;
    status("");
    panel.scrollIntoView({block: "nearest", behavior: "smooth"});
  } catch (error) {
    status(error.message);
  }
}

function renderResult(result) {
  const panel = $("result");
  panel.hidden = false;
  panel.replaceChildren(element("h2", labels[result.status] || result.status));
  if (result.photo_observation) {
    panel.append(element("p", "Observation visuelle du modèle · " + result.photo_observation, "muted"));
  }
  for (const claim of result.answer?.claims || []) {
    const block = element("article", undefined, "claim");
    block.append(element("p", claim.text), element("blockquote", claim.quote),
                 button(claim.source_id, () => openCitation(claim.source_id)));
    panel.append(block);
  }
  if (result.diagram) {
    panel.append(element("div", undefined, "actions"));
    panel.lastChild.append(button("Ouvrir " + result.diagram.figure_id,
                                 () => openCitation(result.diagram.source_id)));
  }
  if (result.answer?.clarification_question) {
    panel.append(element("p", result.answer.clarification_question));
  }
  if (result.status === "needs_clarification") {
    const form = element("form");
    const label = element("label", "Code d’alarme affiché");
    const input = element("input");
    input.required = true;
    input.maxLength = 128;
    input.placeholder = "AL-04";
    label.append(input);
    const submit = element("button", "Envoyer le code", "primary");
    submit.type = "submit";
    form.append(label, submit);
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      operate("/api/resume", () => ({reply: input.value}));
    });
    panel.append(form);
  }
  if (result.records) {
    const groups = [
      ["Historique", result.records.get_equipment_history?.history, "record_id", "summary"],
      ["Tickets ouverts", result.records.get_open_tickets?.tickets, "ticket_id", "title"],
    ];
    for (const [heading, rows, id, title] of groups) {
      if (!rows) continue;
      panel.append(element("h3", heading));
      if (!rows.length) panel.append(element("p", "Aucun enregistrement."));
      for (const row of rows) {
        const block = element("article", undefined, "record");
        block.append(element("strong", row[id]), element("p", row[title]));
        panel.append(block);
      }
    }
  }
  if (result.draft) {
    panel.append(element("p", result.draft.equipment_id, "muted"),
                 element("h3", result.draft.title), element("p", result.draft.description));
    const actions = element("div", undefined, "actions");
    actions.append(button("Approuver et créer", () => operate("/api/resume", () => ({reply: "approve"})), "primary"),
                   button("Rejeter le brouillon", () => operate("/api/resume", () => ({reply: "reject"}))));
    panel.append(actions);
  }
  if (result.ticket) panel.append(element("p", result.ticket.ticket_id + " · " + result.ticket.title));
}

async function operate(path, buildPayload) {
  if (busy) return;
  busy = true;
  status("Traitement en cours…");
  try {
    const result = await api(path, await buildPayload());
    closeSource();
    renderResult(result);
    status("");
  } catch (error) {
    if (error.status === 401) {
      showAccount(null);
      $("login-error").textContent = error.message;
      $("login-error").hidden = false;
    } else {
      status(error.message);
    }
  } finally {
    busy = false;
    refreshMetrics();
  }
}

function encodePhoto(file) {
  if (file.size > 2 * 1024 * 1024) return Promise.reject(new Error("La photo dépasse 2 Mio."));
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",", 2)[1]);
    reader.onerror = () => reject(new Error("La photo ne peut pas être lue."));
    reader.readAsDataURL(file);
  });
}

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const submit = form.querySelector("button[type=submit]");
  const data = Object.fromEntries(new FormData(form));
  submit.disabled = true;
  $("login-error").hidden = true;
  try {
    showAccount(await api("/api/login", data));
  } catch (error) {
    $("login-error").textContent = error.message;
    $("login-error").hidden = false;
  } finally {
    form.elements.password.value = "";
    submit.disabled = false;
  }
});

$("logout").addEventListener("click", async () => {
  try {
    await api("/api/logout", {});
    showAccount(null);
  } catch (error) {
    status(error.message);
  }
});

for (const tab of document.querySelectorAll("[data-tab]")) {
  tab.addEventListener("click", () => {
    for (const item of document.querySelectorAll("[data-tab]")) {
      item.setAttribute("aria-pressed", String(item === tab));
    }
    $("ask-form").hidden = tab.dataset.tab !== "manual";
    $("maintenance-tab").hidden = tab.dataset.tab !== "maintenance";
  });
}

$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const fields = event.currentTarget.elements;
  operate("/api/ask", async () => {
    const data = {question: fields.question.value, visual_hint: fields.visual_hint.value};
    if (fields.photo.files[0]) data.photo = await encodePhoto(fields.photo.files[0]);
    return data;
  });
});

$("read-records").addEventListener("click", () =>
  operate("/api/maintenance", () => ({operation: "equipment_context", equipment_id: $("equipment").value})));
$("ticket-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const fields = event.currentTarget.elements;
  operate("/api/maintenance", () => ({
    operation: "create_ticket", equipment_id: $("equipment").value,
    title: fields.title.value, description: fields.description.value,
  }));
});
$("refresh-metrics").addEventListener("click", refreshMetrics);

Promise.all([api("/healthz"), api("/api/me").catch(() => null)]).then(([health, me]) => {
  if (!health.live_enabled) {
    $("mode").querySelector('option[value="live"]').disabled = true;
    $("login-hint").textContent = "Ce conteneur utilise les exemples enregistrés.";
  }
  showAccount(me);
}).catch(() => {
  $("login-error").textContent = "Le serveur MaintiDoc est indisponible.";
  $("login-error").hidden = false;
});
