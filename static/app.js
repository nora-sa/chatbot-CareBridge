const form = document.getElementById("chatForm");
const input = document.getElementById("question");
const messages = document.getElementById("messages");
const sendButton = document.getElementById("sendButton");
const newChatButton = document.getElementById("newChat");
const historyList = document.getElementById("historyList");
const historyStatus = document.getElementById("historyStatus");
const clearHistoryButton = document.getElementById("clearHistory");
const languageSelect = document.getElementById("languageSelect");
const sidebar = document.getElementById("sidebar");
const sidebarToggle = document.getElementById("sidebarToggle");

const HISTORY_STORAGE_KEY = "carebridge.conversations.v1";
let conversations = [];
let activeConversation = null;
let requestPending = false;

function showHistoryStatus(message) {
  historyStatus.textContent = message;
}

function isStoredMessage(message) {
  return Boolean(
    message
    && typeof message === "object"
    && ["user", "assistant"].includes(message.role)
    && typeof message.text === "string"
    && (
      message.role !== "assistant"
      || (
        (message.sources === undefined || Array.isArray(message.sources))
        && (
          !Array.isArray(message.sources)
          || message.sources.every(source => source && typeof source === "object")
        )
      )
    )
  );
}

function isStoredConversation(conversation) {
  return Boolean(
    conversation
    && typeof conversation === "object"
    && typeof conversation.id === "string"
    && typeof conversation.title === "string"
    && (
      conversation.updatedAt === undefined
      || typeof conversation.updatedAt === "string"
    )
    && Array.isArray(conversation.messages)
    && conversation.messages.every(isStoredMessage)
  );
}

function loadConversations() {
  try {
    const saved = localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!saved) return [];

    const parsed = JSON.parse(saved);
    if (!Array.isArray(parsed)) {
      showHistoryStatus("Historique illisible. Vous pouvez le supprimer depuis ce navigateur.");
      return [];
    }

    const valid = parsed.filter(isStoredConversation);
    if (valid.length !== parsed.length) {
      showHistoryStatus("Certaines discussions illisibles n'ont pas été chargées.");
    }
    return valid.sort((first, second) =>
      (second.updatedAt || "").localeCompare(first.updatedAt || "")
    );
  } catch {
    showHistoryStatus("Historique indisponible dans ce navigateur.");
    return [];
  }
}

function persistConversations() {
  try {
    if (conversations.length === 0) {
      localStorage.removeItem(HISTORY_STORAGE_KEY);
    } else {
      localStorage.setItem(
        HISTORY_STORAGE_KEY,
        JSON.stringify(conversations)
      );
    }
    showHistoryStatus("");
  } catch {
    showHistoryStatus(
      "Enregistrement impossible. L'historique reste temporairement dans cette session."
    );
  }
}

function createConversationId() {
  if (crypto.randomUUID) return crypto.randomUUID();
  return `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

function saveConversation(conversation) {
  conversation.updatedAt = new Date().toISOString();
  const index = conversations.indexOf(conversation);
  if (index > 0) {
    conversations.splice(index, 1);
    conversations.unshift(conversation);
  }
  persistConversations();
  renderHistory();
}

function createWelcome() {
  const welcome = document.createElement("div");
  welcome.className = "welcome";
  welcome.id = "welcome";
  welcome.innerHTML = `
    <section class="welcome-panel" aria-labelledby="welcomeTitle">
      <div class="welcome-content">
        <p class="eyebrow">CAREBRIDGE <span>·</span> VOTRE ASSISTANT SANTÉ</p>
        <h1 id="welcomeTitle">Bonjour ! Je suis CareBridge, votre assistant médical intelligent.</h1>
        <p class="welcome-copy">Comment puis-je vous aider aujourd'hui ?</p>
        <div class="welcome-languages" aria-label="Français et tunisien">
          <span>FR&nbsp; Français</span>
          <span>TN&nbsp; Tunisien</span>
        </div>
      </div>
      <div class="welcome-art" aria-hidden="true">
        <span class="art-orbit"></span>
        <span class="art-orbit-secondary"></span>
        <div class="art-logo"><span class="brand-mark"><span></span></span></div>
        <div class="art-caption"><strong>CareBridge</strong><span>Information santé</span></div>
      </div>
    </section>
    <section class="topics" aria-labelledby="topicsTitle">
      <div class="section-heading">
        <div>
          <h2 id="topicsTitle">Explorer les sujets</h2>
          <p>Choisissez une question pour commencer.</p>
        </div>
        <span class="suggestion-count">Suggestions</span>
      </div>
      <div class="suggestions" aria-label="Suggestions de questions">
        <button type="button" class="suggestion" data-question="À quoi sert le paracétamol ?">
          <span class="suggestion-icon" aria-hidden="true">✳</span>
          <span class="suggestion-text"><strong>Médicaments</strong><small>Paracétamol, indications et précautions</small></span>
          <span class="suggestion-arrow" aria-hidden="true">↗</span>
        </button>
        <button type="button" class="suggestion" data-question="Quels sont les symptômes du diabète ?">
          <span class="suggestion-icon" aria-hidden="true">♡</span>
          <span class="suggestion-text"><strong>Maladies et symptômes</strong><small>Comprendre les signes et facteurs connus</small></span>
          <span class="suggestion-arrow" aria-hidden="true">↗</span>
        </button>
        <button type="button" class="suggestion" data-question="Quelles sont les précautions avec l'ibuprofène ?">
          <span class="suggestion-icon" aria-hidden="true">＋</span>
          <span class="suggestion-text"><strong>Précautions santé</strong><small>Informations générales et prévention</small></span>
          <span class="suggestion-arrow" aria-hidden="true">↗</span>
        </button>
        <button type="button" class="suggestion" data-question="Chnoua ya3mel paracétamol ?">
          <span class="suggestion-icon" aria-hidden="true">ت</span>
          <span class="suggestion-text"><strong>Parler en tunisien</strong><small>Posez votre question en darija tunisienne</small></span>
          <span class="suggestion-arrow" aria-hidden="true">↗</span>
        </button>
      </div>
    </section>`;
  return welcome;
}

function addMessage(text, role, direction = "auto") {
  const row = document.createElement("div");
  row.className = `message-row ${role}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.dir = direction;
  bubble.textContent = text;

  if (role === "bot") {
    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "+";
    row.append(avatar, bubble);
  } else {
    row.append(bubble);
  }

  messages.appendChild(row);
  messages.scrollTop = messages.scrollHeight;
  return row;
}

function createSources(sources) {
  if (!Array.isArray(sources) || sources.length === 0) return null;
  const list = document.createElement("div");
  list.className = "sources";
  const heading = document.createElement("p");
  heading.className = "sources-heading";
  heading.textContent = "Sources";
  list.appendChild(heading);

  for (const source of sources) {
    const item = document.createElement("div");
    const link = document.createElement("a");
    let sourceUrl = null;
    try {
      if (typeof source.url === "string") {
        sourceUrl = new URL(source.url, window.location.href);
      }
    } catch {
      sourceUrl = null;
    }
    if (sourceUrl && sourceUrl.protocol === "https:") {
      link.className = "source-link";
      link.href = sourceUrl.href;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = source.title || source.source_name || "Source médicale";
      item.appendChild(link);
    } else {
      const label = document.createElement("span");
      label.className = "source-label";
      label.textContent = source.title || source.source_name || "Source médicale";
      item.appendChild(label);
    }

    const updated = source.updated_at ? `mise à jour ${source.updated_at}` : null;
    const details = [
      source.source_name,
      source.jurisdiction && `Territoire : ${source.jurisdiction}`,
      source.section && `rubrique ${source.section} ${source.section_title || ""}`,
      source.disclaimer,
      updated
    ]
      .filter(Boolean)
      .join(" · ");
    if (details) {
      const detail = document.createElement("div");
      detail.className = "source-detail";
      detail.textContent = details;
      item.appendChild(detail);
    }
    list.appendChild(item);
  }
  return list;
}

function addFeedbackControls(container) {
  const tools = document.createElement("div");
  tools.className = "response-tools";
  const status = document.createElement("span");
  status.className = "tool-status";
  status.setAttribute("role", "status");

  const copyButton = document.createElement("button");
  copyButton.className = "tool-button";
  copyButton.type = "button";
  copyButton.textContent = "Copier";
  copyButton.addEventListener("click", async () => {
    const answer = container.dataset.answer || "";
    try {
      await navigator.clipboard.writeText(answer);
      status.textContent = "Réponse copiée.";
    } catch {
      status.textContent = "Copie indisponible dans ce navigateur.";
    }
  });
  tools.appendChild(copyButton);

  for (const [rating, label] of [["useful", "Utile"], ["not_useful", "Pas utile"]]) {
    const button = document.createElement("button");
    button.className = "tool-button";
    button.type = "button";
    button.textContent = label;
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", async () => {
      try {
        const response = await fetch("/api/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ rating })
        });
        if (!response.ok) throw new Error("Le feedback n'a pas été envoyé.");
        for (const sibling of tools.querySelectorAll("[aria-pressed]")) {
          sibling.setAttribute("aria-pressed", String(sibling === button));
        }
        status.textContent = "Merci pour votre retour.";
      } catch {
        status.textContent = "Feedback indisponible pour le moment.";
      }
    });
    tools.appendChild(button);
  }

  tools.appendChild(status);
  return tools;
}

function renderAssistantMessage(message) {
  const group = document.createElement("div");
  group.className = "assistant-group";
  group.dataset.answer = message.text;

  const row = document.createElement("div");
  row.className = "message-row bot";
  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = "+";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.dir = /[\u0600-\u06ff]/.test(message.text) ? "rtl" : "auto";
  bubble.textContent = message.text;
  row.append(avatar, bubble);
  group.appendChild(row);

  const sources = createSources(message.sources);
  if (sources) group.appendChild(sources);
  group.appendChild(addFeedbackControls(group));
  messages.appendChild(group);
  messages.scrollTop = messages.scrollHeight;
}

function renderConversation(conversation) {
  if (requestPending) return;
  activeConversation = conversation;
  messages.replaceChildren();
  for (const message of conversation.messages) {
    if (message.role === "assistant") renderAssistantMessage(message);
    else addMessage(message.text, "user");
  }
  renderHistory();
  closeSidebar();
}

function renderHistory() {
  historyList.replaceChildren();
  clearHistoryButton.hidden = conversations.length === 0;
  clearHistoryButton.disabled = requestPending;
  newChatButton.disabled = requestPending;
  if (conversations.length === 0) {
    const empty = document.createElement("p");
    empty.className = "history-empty";
    empty.textContent = "Vos discussions apparaîtront ici.";
    historyList.appendChild(empty);
    return;
  }

  for (const conversation of conversations) {
    const entry = document.createElement("div");
    entry.className = "history-entry";
    const button = document.createElement("button");
    button.className = "history-item";
    if (conversation.id === activeConversation?.id) button.classList.add("active");
    button.type = "button";
    button.disabled = requestPending;
    button.textContent = conversation.title;
    button.title = conversation.title;
    button.addEventListener("click", () => renderConversation(conversation));
    const deleteButton = document.createElement("button");
    deleteButton.className = "history-delete";
    deleteButton.type = "button";
    deleteButton.disabled = requestPending;
    deleteButton.textContent = "×";
    deleteButton.setAttribute(
      "aria-label",
      `Supprimer la discussion : ${conversation.title}`
    );
    deleteButton.addEventListener("click", (event) => {
      event.stopPropagation();
      if (requestPending) return;
      if (!window.confirm("Supprimer cette discussion de ce navigateur ?")) {
        return;
      }
      const index = conversations.indexOf(conversation);
      if (index >= 0) conversations.splice(index, 1);
      if (activeConversation?.id === conversation.id) {
        activeConversation = null;
        messages.replaceChildren(createWelcome());
      }
      persistConversations();
      renderHistory();
    });
    entry.append(button, deleteButton);
    historyList.appendChild(entry);
  }
}

function closeSidebar() {
  sidebar.classList.remove("open");
  sidebarToggle.setAttribute("aria-expanded", "false");
}

async function sendQuestion(value) {
  const question = value.trim();
  if (!question || requestPending) return;

  if (!activeConversation) {
    activeConversation = {
      id: createConversationId(),
      title: question.length > 42 ? `${question.slice(0, 39)}…` : question,
      messages: []
    };
    conversations.unshift(activeConversation);
  }

  messages.querySelector(".welcome")?.remove();
  activeConversation.messages.push({ role: "user", text: question });
  addMessage(question, "user");
  saveConversation(activeConversation);
  input.value = "";
  input.style.height = "";
  sendButton.disabled = true;
  requestPending = true;
  renderHistory();
  const typing = addMessage("Recherche dans les sources médicales…", "bot");
  typing.querySelector(".bubble").classList.add("typing");
  closeSidebar();

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        language: languageSelect.value
      })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Erreur du serveur.");
    if (typeof data.answer !== "string" || !data.answer.trim()) {
      throw new Error("Le service a renvoyé une réponse vide.");
    }
    typing.remove();
    const assistantMessage = {
      role: "assistant",
      text: data.answer,
      sources: Array.isArray(data.sources) ? data.sources : [],
      language: data.language || "fr"
    };
    activeConversation.messages.push(assistantMessage);
    saveConversation(activeConversation);
    renderAssistantMessage(assistantMessage);
  } catch (error) {
    typing.querySelector(".bubble").classList.remove("typing");
    typing.querySelector(".bubble").textContent =
      `Une erreur est survenue : ${error.message}`;
  } finally {
    sendButton.disabled = false;
    requestPending = false;
    renderHistory();
    input.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  sendQuestion(input.value);
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendQuestion(input.value);
  }
});

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 130)}px`;
});

messages.addEventListener("click", (event) => {
  const suggestion = event.target.closest(".suggestion");
  if (suggestion) sendQuestion(suggestion.dataset.question || "");
});

newChatButton.addEventListener("click", () => {
  if (requestPending) return;
  activeConversation = null;
  messages.replaceChildren(createWelcome());
  closeSidebar();
  input.value = "";
  input.focus();
});

clearHistoryButton.addEventListener("click", () => {
  if (requestPending || conversations.length === 0) return;
  if (!window.confirm("Supprimer tout l'historique de ce navigateur ?")) return;
  conversations = [];
  activeConversation = null;
  messages.replaceChildren(createWelcome());
  persistConversations();
  renderHistory();
});

sidebarToggle.addEventListener("click", () => {
  const isOpen = sidebar.classList.toggle("open");
  sidebarToggle.setAttribute("aria-expanded", String(isOpen));
});

conversations = loadConversations();
renderHistory();
