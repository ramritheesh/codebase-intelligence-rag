/**
 * Frontend logic for Codebase Intelligence RAG Single-Page Application.
 */

document.addEventListener("DOMContentLoaded", () => {
  // Elements - Health & Status
  const badgeOllama = document.getElementById("badge-ollama");
  const badgeDb = document.getElementById("badge-db");
  const badgeEmbedder = document.getElementById("badge-embedder");
  const btnRefreshHealth = document.getElementById("btn-refresh-health");
  const repoStatusLabel = document.getElementById("repo-status-label");
  const repoPathInput = document.getElementById("repo-path-input");
  const btnIndex = document.getElementById("btn-index");
  const indexSpinner = document.getElementById("index-spinner");
  const indexMeta = document.getElementById("index-meta-details");
  const statFiles = document.getElementById("stat-files");
  const statChunks = document.getElementById("stat-chunks");
  const statTime = document.getElementById("stat-time");
  const statLanguages = document.getElementById("stat-languages");
  const indexMessage = document.getElementById("index-message");

  // Tabs
  const tabBtns = document.querySelectorAll(".tab-btn");
  const tabContents = document.querySelectorAll(".tab-content");

  // Elements - Ask
  const askInput = document.getElementById("ask-input");
  const askTopK = document.getElementById("ask-top-k");
  const btnAsk = document.getElementById("btn-ask");
  const askSpinner = document.getElementById("ask-spinner");
  const answerContainer = document.getElementById("answer-container");
  const answerStatusPill = document.getElementById("answer-status-pill");
  const answerModelTag = document.getElementById("answer-model-tag");
  const answerLatencyTag = document.getElementById("answer-latency-tag");
  const answerText = document.getElementById("answer-text");
  const abstentionBox = document.getElementById("abstention-box");
  const abstentionText = document.getElementById("abstention-text");
  const citationsSection = document.getElementById("citations-section");
  const citationCount = document.getElementById("citation-count");
  const citationsList = document.getElementById("citations-list");
  const evidenceCount = document.getElementById("evidence-count");
  const evidenceList = document.getElementById("evidence-list");
  const btnCopyAnswer = document.getElementById("btn-copy-answer");

  // Elements - Search
  const searchInput = document.getElementById("search-input");
  const searchMode = document.getElementById("search-mode");
  const searchTopK = document.getElementById("search-top-k");
  const btnSearch = document.getElementById("btn-search");
  const searchSpinner = document.getElementById("search-spinner");
  const searchMetaBar = document.getElementById("search-meta-bar");
  const searchStatsText = document.getElementById("search-stats-text");
  const searchResultsList = document.getElementById("search-results-list");

  // Escape HTML helper
  function escapeHtml(text) {
    if (!text) return "";
    return text
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  // Format path to prevent leaking private home directory absolute paths
  function formatDisplayPath(p) {
    if (!p) return "";
    const needle = "codebase-intelligence-rag/";
    const idx = p.indexOf(needle);
    if (idx !== -1) {
      return p.substring(idx + needle.length);
    }
    const parts = p.split("/").filter(Boolean);
    if (parts.length > 2) {
      return parts.slice(-2).join("/");
    }
    return p;
  }

  // --- Health & Status Fetchers ---

  async function checkHealth() {
    try {
      const res = await fetch("/health");
      if (!res.ok) throw new Error("Health check failed");
      const data = await res.json();

      // Ollama badge
      if (data.ollama && data.ollama.available) {
        badgeOllama.className = "badge badge-success";
        badgeOllama.textContent = `Ollama: ${data.ollama.model} (Online)`;
      } else {
        badgeOllama.className = "badge badge-error";
        badgeOllama.textContent = "Ollama: Offline (11434)";
      }

      // DB badge
      if (data.database && data.database.connected) {
        badgeDb.className = "badge badge-success";
        badgeDb.textContent = `DB: SQLite FTS5 (${data.database.chunk_count} chunks)`;
      } else {
        badgeDb.className = "badge badge-error";
        badgeDb.textContent = "DB: Disconnected";
      }

      // Embedder badge
      if (data.embedder) {
        badgeEmbedder.className = "badge badge-success";
        badgeEmbedder.textContent = `Embedder: ${data.embedder.model} (${data.embedder.dimension}d)`;
      }
    } catch (err) {
      badgeOllama.className = "badge badge-error";
      badgeOllama.textContent = "Ollama: Error";
      badgeDb.className = "badge badge-error";
      badgeDb.textContent = "DB: Error";
    }
  }

  async function checkStatus() {
    try {
      const res = await fetch("/status");
      if (!res.ok) return;
      const data = await res.json();

      if (data.indexed && data.total_files > 0) {
        repoStatusLabel.textContent = `Indexed: ${formatDisplayPath(data.repository_path) || "Repository"} (${data.total_files} files, ${data.total_chunks} chunks)`;
        repoStatusLabel.style.color = "var(--accent-green)";
        statFiles.textContent = data.total_files;
        statChunks.textContent = data.total_chunks;
        
        const langs = Object.entries(data.languages || {})
          .map(([lang, count]) => `${lang}: ${count}`)
          .join(", ");
        statLanguages.textContent = langs ? `Languages: ${langs}` : "";
        indexMeta.style.display = "flex";
      } else {
        repoStatusLabel.textContent = "No repository indexed yet";
        repoStatusLabel.style.color = "var(--text-muted)";
      }
    } catch (err) {
      console.warn("Status check failed", err);
    }
  }

  btnRefreshHealth.addEventListener("click", () => {
    checkHealth();
    checkStatus();
  });

  // --- Tab Navigation ---

  tabBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      tabBtns.forEach(b => b.classList.remove("active"));
      tabContents.forEach(c => c.classList.remove("active"));
      btn.classList.add("active");
      const targetId = btn.getAttribute("data-tab");
      document.getElementById(targetId).classList.add("active");
    });
  });

  // --- Ingestion & Indexing ---

  btnIndex.addEventListener("click", async () => {
    const repoPath = repoPathInput.value.trim();
    if (!repoPath) {
      showIndexMessage("Please enter a valid local repository directory path.", "error");
      return;
    }

    btnIndex.disabled = true;
    indexSpinner.style.display = "inline-block";
    showIndexMessage("Scanning repository and constructing syntax chunks & dense vectors...", "info");

    try {
      const res = await fetch("/index", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ repo_path: repoPath }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Indexing failed");
      }

      showIndexMessage(
        `Successfully indexed ${data.total_files} files (${data.total_chunks} syntactic chunks) in ${data.duration_seconds}s.`,
        "success"
      );

      statFiles.textContent = data.total_files;
      statChunks.textContent = data.total_chunks;
      statTime.textContent = `${data.duration_seconds}s`;
      indexMeta.style.display = "flex";

      await checkStatus();
      await checkHealth();
    } catch (err) {
      showIndexMessage(`Indexing error: ${err.message}`, "error");
    } finally {
      btnIndex.disabled = false;
      indexSpinner.style.display = "none";
    }
  });

  function showIndexMessage(msg, type) {
    indexMessage.style.display = "block";
    indexMessage.className = `alert-message ${type === "success" ? "alert-success" : type === "error" ? "alert-error" : ""}`;
    indexMessage.textContent = msg;
  }

  // --- Grounded Q&A Execution ---

  btnAsk.addEventListener("click", async () => {
    const question = askInput.value.trim();
    if (!question) {
      alert("Please enter a question.");
      return;
    }

    const topK = parseInt(askTopK.value, 10) || 4;

    btnAsk.disabled = true;
    askSpinner.style.display = "inline-block";
    answerContainer.style.display = "none";

    try {
      const res = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: topK }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Answering request failed");
      }

      renderAnswer(data);
    } catch (err) {
      alert(`Error generating answer: ${err.message}`);
    } finally {
      btnAsk.disabled = false;
      askSpinner.style.display = "none";
    }
  });

  function renderAnswer(data) {
    answerContainer.style.display = "block";

    // Status pill
    const status = data.status || "answered";
    answerStatusPill.textContent = status.toUpperCase();
    answerStatusPill.className = `status-indicator status-${status.toLowerCase()}`;

    // Metadata tags
    answerModelTag.textContent = data.model_name || "qwen2.5:0.5b";
    answerLatencyTag.textContent = `${data.latency_seconds || 0}s`;

    // Main answer text
    answerText.textContent = data.answer || "No response generated.";

    // Abstention box
    if (data.status === "abstained" || data.abstention_reason) {
      abstentionBox.style.display = "block";
      abstentionText.textContent = data.abstention_reason || "Deterministic gate determined evidence was insufficient or out of scope.";
    } else {
      abstentionBox.style.display = "none";
    }

    // Citations
    const citations = data.citations || [];
    citationCount.textContent = citations.length;
    citationsList.innerHTML = "";

    if (citations.length > 0) {
      citationsSection.style.display = "block";
      citations.forEach(c => {
        const card = document.createElement("div");
        card.className = "citation-card";
        card.innerHTML = `
          <div class="citation-header">
            <span class="citation-location">${escapeHtml(c.file_path)}:${c.start_line}-${c.end_line}</span>
            ${c.symbol_name ? `<span class="citation-symbol">${escapeHtml(c.symbol_name)}</span>` : ""}
          </div>
          ${c.claim_sentence ? `<div class="citation-claim"><strong>Claim:</strong> "${escapeHtml(c.claim_sentence)}"</div>` : ""}
          <div class="citation-claim"><small>${escapeHtml(c.verification_note || "Line range and file verified against indexed chunk")}</small></div>
          ${c.excerpt ? `<div class="citation-excerpt">${escapeHtml(c.excerpt)}</div>` : ""}
        `;
        citationsList.appendChild(card);
      });
    } else {
      citationsSection.style.display = "none";
    }

    // Retrieved Evidence Chunks
    const evidence = data.retrieved_evidence || [];
    evidenceCount.textContent = evidence.length;
    evidenceList.innerHTML = "";

    evidence.forEach(ev => {
      const evCard = document.createElement("div");
      evCard.className = "citation-card";
      evCard.innerHTML = `
        <div class="citation-header">
          <span class="citation-location">${escapeHtml(ev.file_path)}:${ev.start_line}-${ev.end_line}</span>
          <span class="tag-score">Score: ${ev.score}</span>
        </div>
        <div class="citation-excerpt">${escapeHtml(ev.content)}</div>
      `;
      evidenceList.appendChild(evCard);
    });

    // Scroll to answer
    answerContainer.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // Copy Answer
  btnCopyAnswer.addEventListener("click", () => {
    const text = answerText.textContent;
    navigator.clipboard.writeText(text).then(() => {
      const orig = btnCopyAnswer.textContent;
      btnCopyAnswer.textContent = "Copied!";
      setTimeout(() => { btnCopyAnswer.textContent = orig; }, 1800);
    });
  });

  // --- Hybrid Search Execution ---

  btnSearch.addEventListener("click", async () => {
    const query = searchInput.value.trim();
    if (!query) {
      alert("Please enter a search query.");
      return;
    }

    const mode = searchMode.value;
    const topK = parseInt(searchTopK.value, 10) || 5;

    btnSearch.disabled = true;
    searchSpinner.style.display = "inline-block";
    searchMetaBar.style.display = "none";
    searchResultsList.innerHTML = "";

    try {
      const res = await fetch("/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, mode, top_k: topK }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Search request failed");
      }

      renderSearchResults(data);
    } catch (err) {
      alert(`Search error: ${err.message}`);
    } finally {
      btnSearch.disabled = false;
      searchSpinner.style.display = "none";
    }
  });

  // Allow pressing Enter in search box
  searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      btnSearch.click();
    }
  });

  function renderSearchResults(data) {
    searchMetaBar.style.display = "block";
    searchStatsText.textContent = `Found ${data.total_results} results in ${data.duration_ms}ms using ${data.mode.toUpperCase()} retrieval.`;

    searchResultsList.innerHTML = "";
    if (data.results.length === 0) {
      searchResultsList.innerHTML = `<div class="stat-pill" style="margin-top:10px;">No matching code chunks found for '${escapeHtml(data.query)}'.</div>`;
      return;
    }

    data.results.forEach((item, idx) => {
      const card = document.createElement("div");
      card.className = "result-card";
      card.innerHTML = `
        <div class="result-header">
          <div class="result-coords">
            <span class="result-path">${escapeHtml(item.file_path)}</span>
            <span class="result-lines">lines ${item.start_line}-${item.end_line}</span>
            ${item.symbol_name ? `<span class="citation-symbol">${escapeHtml(item.symbol_name)}</span>` : ""}
          </div>
          <div class="result-meta-tags">
            <span class="tag-method">${escapeHtml(item.method)}</span>
            <span class="tag-score">Score: ${item.score}</span>
          </div>
        </div>
        <div class="result-code-box">
          <button class="btn-copy-code" data-code="${escapeHtml(item.content)}">Copy</button>
          <code>${escapeHtml(item.content)}</code>
        </div>
      `;
      searchResultsList.appendChild(card);
    });

    // Add copy listeners for each code block
    searchResultsList.querySelectorAll(".btn-copy-code").forEach(btn => {
      btn.addEventListener("click", () => {
        const code = btn.getAttribute("data-code");
        navigator.clipboard.writeText(code).then(() => {
          const orig = btn.textContent;
          btn.textContent = "Copied!";
          setTimeout(() => { btn.textContent = orig; }, 1500);
        });
      });
    });
  }

  // Handle URL query parameters for reproducible navigation and deep linking
  async function handleUrlParams() {
    const params = new URLSearchParams(window.location.search);
    const repoParam = params.get("repo");
    const actionParam = params.get("action");
    const tabParam = params.get("tab");
    const queryParam = params.get("q");
    const modeParam = params.get("mode");
    const topkParam = params.get("top_k");
    const expandEvidenceParam = params.get("expand_evidence");

    if (tabParam === "search") {
      const searchTabBtn = document.querySelector('[data-tab="search-tab"]');
      if (searchTabBtn) searchTabBtn.click();
    } else if (tabParam === "ask") {
      const askTabBtn = document.querySelector('[data-tab="ask-tab"]');
      if (askTabBtn) askTabBtn.click();
    }

    if (repoParam) {
      repoPathInput.value = repoParam;
      if (actionParam === "index") {
        btnIndex.click();
      }
    }

    if (queryParam) {
      if (tabParam === "search") {
        searchInput.value = queryParam;
        if (modeParam) searchMode.value = modeParam;
        if (topkParam) searchTopK.value = topkParam;
        btnSearch.click();
      } else {
        askInput.value = queryParam;
        if (topkParam) askTopK.value = topkParam;
        btnAsk.click();
      }
    }

    if (expandEvidenceParam === "true") {
      const checkDrawer = setInterval(() => {
        const drawer = document.getElementById("evidence-drawer");
        if (drawer && drawer.parentElement && drawer.parentElement.style.display !== "none") {
          drawer.open = true;
          clearInterval(checkDrawer);
        }
      }, 300);
      setTimeout(() => clearInterval(checkDrawer), 10000);
    }
  }

  // Initial Health & Status checks, followed by URL parameters
  Promise.all([checkHealth(), checkStatus()]).then(() => {
    handleUrlParams();
  });
});
