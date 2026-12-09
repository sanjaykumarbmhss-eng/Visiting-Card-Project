/* SmartBiz Scanner: compression, webcam, OCR extract, dynamic rows, JSON save contract & 409 handling */

document.addEventListener("DOMContentLoaded", () => {
  const MAX_DIMENSION = 1600;
  const JPEG_QUALITY = 0.85;

  const state = {
    frontBlob: null,
    backBlob: null,
    frontDataUrl: null,
    backDataUrl: null,
    ocrResult: null,
    scanId: null,
    images: { front_path: "", back_path: "" },
    activeCameraSide: "front",
    stream: null,
    contacts: [],
    phones: [],
    emails: [],
    materials: [],
  };

  const stepCapture = document.getElementById("stepCapture");
  const stepReview = document.getElementById("stepReview");
  const extractBtn = document.getElementById("extractBtn");
  const backToCaptureBtn = document.getElementById("backToCaptureBtn");
  const discardScanBtn = document.getElementById("discardScanBtn");
  const reviewForm = document.getElementById("reviewForm");
  const saveAndViewBtn = document.getElementById("saveAndViewBtn");
  const saveAndNextBtn = document.getElementById("saveAndNextBtn");
  const httpsWarning = document.getElementById("httpsWarning");
  const todayScanCount = document.getElementById("todayScanCount");

  const contactsRowsContainer = document.getElementById("contactsRowsContainer");
  const phonesRowsContainer = document.getElementById("phonesRowsContainer");
  const emailsRowsContainer = document.getElementById("emailsRowsContainer");
  const materialsRowsContainer = document.getElementById("materialsRowsContainer");

  const addContactRowBtn = document.getElementById("addContactRowBtn");
  const addPhoneRowBtn = document.getElementById("addPhoneRowBtn");
  const addEmailRowBtn = document.getElementById("addEmailRowBtn");
  const addMaterialRowBtn = document.getElementById("addMaterialRowBtn");

  const webcamModalEl = document.getElementById("webcamModal");
  const webcamModal = webcamModalEl ? new bootstrap.Modal(webcamModalEl) : null;
  const webcamVideo = document.getElementById("webcamVideo");
  const snapPhotoBtn = document.getElementById("snapPhotoBtn");

  const isSecureContext =
    window.isSecureContext ||
    location.hostname === "localhost" ||
    location.hostname === "127.0.0.1";

  if (!isSecureContext && httpsWarning) {
    httpsWarning.classList.remove("d-none");
  }

  // Prevent accidental Enter-key form reload
  if (reviewForm) {
    reviewForm.addEventListener("submit", (e) => e.preventDefault());
  }

  function esc(val) {
    return window.SmartBiz.escapeHtml(val == null ? "" : String(val));
  }

  function applyConfidenceBadge(badgeEl, confScore, sourceLabel, inputEl) {
    if (!badgeEl) return;
    if (inputEl) inputEl.classList.remove("low-confidence-input", "is-invalid");
    if (confScore === undefined || confScore === null || confScore <= 0) {
      badgeEl.textContent = "Not found";
      badgeEl.className = "badge text-bg-secondary confidence-badge";
      badgeEl.title = "Not detected on card";
      return;
    }
    const pct = Math.round(Number(confScore) * 100);
    const srcText = sourceLabel ? ` (${sourceLabel})` : "";
    badgeEl.textContent = `${pct}%${srcText}`;
    badgeEl.title = `Confidence: ${pct}%${sourceLabel ? " · Side: " + sourceLabel : ""}`;
    if (confScore >= 0.85) {
      badgeEl.className = "badge text-bg-success confidence-badge";
    } else if (confScore >= 0.60) {
      badgeEl.className = "badge text-bg-warning confidence-badge";
      if (inputEl) inputEl.classList.add("low-confidence-input");
    } else {
      badgeEl.className = "badge text-bg-danger confidence-badge";
      if (inputEl) inputEl.classList.add("is-invalid");
    }
  }

  function syncContactsFromDom() {
    if (!contactsRowsContainer) return;
    state.contacts = Array.from(contactsRowsContainer.querySelectorAll(".contact-row")).map((row) => ({
      name: row.querySelector(".contact-name").value.trim(),
      designation: row.querySelector(".contact-designation").value.trim(),
      is_primary: row.querySelector(".contact-primary").checked,
    }));
  }

  function renderContactsRows() {
    if (!contactsRowsContainer) return;
    const rows = state.contacts.length ? state.contacts : [{ name: "", designation: "", is_primary: true }];
    state.contacts = rows;
    contactsRowsContainer.innerHTML = rows
      .map(
        (c, idx) => `
      <div class="row g-2 align-items-center contact-row border rounded p-2 bg-light" data-idx="${idx}">
        <div class="col-md-5">
          <input type="text" class="form-control form-control-sm contact-name" placeholder="Contact Name" value="${esc(c.name)}">
        </div>
        <div class="col-md-4">
          <input type="text" class="form-control form-control-sm contact-designation" placeholder="Designation" value="${esc(c.designation)}">
        </div>
        <div class="col-auto">
          <div class="form-check mb-0">
            <input class="form-check-input contact-primary" type="radio" name="primary_contact_radio" ${c.is_primary ? "checked" : ""} title="Primary contact">
            <label class="form-check-label small">Primary</label>
          </div>
        </div>
        <div class="col-auto ms-auto">
          <button type="button" class="btn btn-sm btn-outline-danger remove-contact-btn" data-idx="${idx}" title="Remove contact">&times;</button>
        </div>
      </div>`
      )
      .join("");

    contactsRowsContainer.querySelectorAll(".remove-contact-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncContactsFromDom();
        state.contacts.splice(Number(btn.dataset.idx), 1);
        if (state.contacts.length && !state.contacts.some((c) => c.is_primary)) {
          state.contacts[0].is_primary = true;
        }
        renderContactsRows();
      });
    });
  }

  function syncPhonesFromDom() {
    if (!phonesRowsContainer) return;
    state.phones = Array.from(phonesRowsContainer.querySelectorAll(".phone-row")).map((row) => ({
      raw: row.querySelector(".phone-raw").value.trim(),
      normalized: row.querySelector(".phone-raw").value.replace(/\D/g, ""),
      type: row.querySelector(".phone-type").value,
      contact_index: 0,
      source: row.querySelector(".phone-source").value || "front",
    }));
  }

  function renderPhonesRows() {
    if (!phonesRowsContainer) return;
    const rows = state.phones.length
      ? state.phones
      : [{ raw: "", normalized: "", type: "mobile", contact_index: 0, source: "front" }];
    state.phones = rows;
    phonesRowsContainer.innerHTML = rows
      .map(
        (p, idx) => `
      <div class="row g-2 align-items-center phone-row border rounded p-2 bg-light" data-idx="${idx}">
        <div class="col-md-5">
          <input type="tel" class="form-control form-control-sm phone-raw" placeholder="Phone Number" value="${esc(p.raw)}">
          <div class="invalid-feedback d-block d-none phone-err"></div>
        </div>
        <div class="col-md-3">
          <select class="form-select form-select-sm phone-type">
            <option value="mobile" ${p.type !== "landline" ? "selected" : ""}>Mobile</option>
            <option value="landline" ${p.type === "landline" ? "selected" : ""}>Landline</option>
          </select>
        </div>
        <div class="col-md-2">
          <select class="form-select form-select-sm phone-source">
            <option value="front" ${p.source === "front" ? "selected" : ""}>Front</option>
            <option value="back" ${p.source === "back" ? "selected" : ""}>Back</option>
            <option value="manual" ${p.source === "manual" ? "selected" : ""}>Manual</option>
          </select>
        </div>
        <div class="col-auto ms-auto">
          <button type="button" class="btn btn-sm btn-outline-danger remove-phone-btn" data-idx="${idx}" title="Remove phone">&times;</button>
        </div>
      </div>`
      )
      .join("");

    phonesRowsContainer.querySelectorAll(".remove-phone-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncPhonesFromDom();
        state.phones.splice(Number(btn.dataset.idx), 1);
        renderPhonesRows();
      });
    });
  }

  function syncEmailsFromDom() {
    if (!emailsRowsContainer) return;
    state.emails = Array.from(emailsRowsContainer.querySelectorAll(".email-row")).map((row) => ({
      email: row.querySelector(".email-addr").value.trim(),
      is_primary: row.querySelector(".email-primary").checked,
      source: row.querySelector(".email-source").value || "front",
    }));
  }

  function renderEmailsRows() {
    if (!emailsRowsContainer) return;
    const rows = state.emails.length
      ? state.emails
      : [{ email: "", is_primary: true, source: "front" }];
    state.emails = rows;
    emailsRowsContainer.innerHTML = rows
      .map(
        (e, idx) => `
      <div class="row g-2 align-items-center email-row border rounded p-2 bg-light" data-idx="${idx}">
        <div class="col-md-6">
          <input type="email" class="form-control form-control-sm email-addr" placeholder="Email address" value="${esc(e.email)}">
          <div class="invalid-feedback d-block d-none email-err"></div>
        </div>
        <div class="col-md-2">
          <select class="form-select form-select-sm email-source">
            <option value="front" ${e.source === "front" ? "selected" : ""}>Front</option>
            <option value="back" ${e.source === "back" ? "selected" : ""}>Back</option>
            <option value="manual" ${e.source === "manual" ? "selected" : ""}>Manual</option>
          </select>
        </div>
        <div class="col-auto">
          <div class="form-check mb-0">
            <input class="form-check-input email-primary" type="radio" name="primary_email_radio" ${e.is_primary ? "checked" : ""}>
            <label class="form-check-label small">Primary</label>
          </div>
        </div>
        <div class="col-auto ms-auto">
          <button type="button" class="btn btn-sm btn-outline-danger remove-email-btn" data-idx="${idx}" title="Remove email">&times;</button>
        </div>
      </div>`
      )
      .join("");

    emailsRowsContainer.querySelectorAll(".remove-email-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncEmailsFromDom();
        state.emails.splice(Number(btn.dataset.idx), 1);
        if (state.emails.length && !state.emails.some((em) => em.is_primary)) {
          state.emails[0].is_primary = true;
        }
        renderEmailsRows();
      });
    });
  }

  function syncMaterialsFromDom() {
    if (!materialsRowsContainer) return;
    state.materials = Array.from(materialsRowsContainer.querySelectorAll(".material-row")).map((row) => ({
      name: row.querySelector(".material-name").value.trim(),
      item_type: row.querySelector(".material-type").value,
      category: row.querySelector(".material-category").value.trim(),
      subcategory: row.querySelector(".material-subcategory").value.trim(),
      evidence_text: row.dataset.evidence || "",
    }));
  }

  function renderMaterialsRows() {
    if (!materialsRowsContainer) return;
    const rows = state.materials.length
      ? state.materials
      : [{ name: "", item_type: "product", category: "", subcategory: "", evidence_text: "" }];
    state.materials = rows;
    materialsRowsContainer.innerHTML = rows
      .map(
        (m, idx) => `
      <div class="row g-2 align-items-center material-row border rounded p-2 bg-light" data-idx="${idx}" data-evidence="${esc(m.evidence_text || "")}">
        <div class="col-md-4">
          <input type="text" class="form-control form-control-sm material-name" list="materialsDatalist" placeholder="Product / Material / Service" value="${esc(m.name)}">
        </div>
        <div class="col-md-3">
          <select class="form-select form-select-sm material-type">
            <option value="product" ${m.item_type === "product" ? "selected" : ""}>Product</option>
            <option value="material" ${m.item_type === "material" ? "selected" : ""}>Material</option>
            <option value="equipment" ${m.item_type === "equipment" ? "selected" : ""}>Equipment</option>
            <option value="service" ${m.item_type === "service" ? "selected" : ""}>Service</option>
          </select>
        </div>
        <div class="col-md-3">
          <input type="text" class="form-control form-control-sm material-category" list="materialCategoryDatalist" placeholder="Category (editable)" value="${esc(m.category)}">
        </div>
        <div class="col-md-1 d-none d-md-block">
          <input type="hidden" class="material-subcategory" value="${esc(m.subcategory)}">
        </div>
        <div class="col-auto ms-auto">
          <button type="button" class="btn btn-sm btn-outline-danger remove-material-btn" data-idx="${idx}" title="Remove material">&times;</button>
        </div>
      </div>`
      )
      .join("");

    materialsRowsContainer.querySelectorAll(".remove-material-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncMaterialsFromDom();
        state.materials.splice(Number(btn.dataset.idx), 1);
        renderMaterialsRows();
      });
    });
  }

  if (addContactRowBtn) {
    addContactRowBtn.addEventListener("click", () => {
      syncContactsFromDom();
      state.contacts.push({ name: "", designation: "", is_primary: state.contacts.length === 0 });
      renderContactsRows();
    });
  }
  if (addPhoneRowBtn) {
    addPhoneRowBtn.addEventListener("click", () => {
      syncPhonesFromDom();
      state.phones.push({ raw: "", normalized: "", type: "mobile", contact_index: 0, source: "manual" });
      renderPhonesRows();
    });
  }
  if (addEmailRowBtn) {
    addEmailRowBtn.addEventListener("click", () => {
      syncEmailsFromDom();
      state.emails.push({ email: "", is_primary: state.emails.length === 0, source: "manual" });
      renderEmailsRows();
    });
  }
  if (addMaterialRowBtn) {
    addMaterialRowBtn.addEventListener("click", () => {
      syncMaterialsFromDom();
      state.materials.push({ name: "", item_type: "product", category: "", subcategory: "", evidence_text: "" });
      renderMaterialsRows();
    });
  }

  // Image Compression (max 1600px, JPEG 0.85 Blob)
  async function compressImageFile(fileOrBlob) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      const url = URL.createObjectURL(fileOrBlob);
      img.onload = () => {
        URL.revokeObjectURL(url);
        let { width, height } = img;
        const longest = Math.max(width, height);
        if (longest > MAX_DIMENSION) {
          const scale = MAX_DIMENSION / longest;
          width = Math.round(width * scale);
          height = Math.round(height * scale);
        }
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        canvas.getContext("2d").drawImage(img, 0, 0, width, height);
        canvas.toBlob(
          (blob) => {
            if (!blob) {
              reject(new Error("Image compression failed."));
              return;
            }
            resolve({ blob, dataUrl: canvas.toDataURL("image/jpeg", JPEG_QUALITY) });
          },
          "image/jpeg",
          JPEG_QUALITY
        );
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error("Could not read selected image file."));
      };
      img.src = url;
    });
  }

  async function handleSelectedFile(side, file) {
    if (!file) return;
    try {
      const { blob, dataUrl } = await compressImageFile(file);
      if (blob.size > 5 * 1024 * 1024) {
        window.SmartBiz.showToast("Compressed image still exceeds 5 MB limit.", "danger");
        return;
      }
      if (side === "front") {
        state.frontBlob = blob;
        state.frontDataUrl = dataUrl;
      } else {
        state.backBlob = blob;
        state.backDataUrl = dataUrl;
      }
      updateSidePreview(side, dataUrl);
      extractBtn.disabled = !state.frontBlob;
    } catch (err) {
      window.SmartBiz.showToast(err.message || "Invalid image.", "danger");
    }
  }

  function updateSidePreview(side, dataUrl) {
    const previewWrap = document.getElementById(`${side}PreviewWrap`);
    const previewImg = document.getElementById(`${side}PreviewImg`);
    const emptyWrap = document.getElementById(`${side}EmptyWrap`);
    if (dataUrl) {
      previewImg.src = dataUrl;
      previewWrap.classList.remove("d-none");
      emptyWrap.classList.add("d-none");
    } else {
      previewImg.src = "";
      previewWrap.classList.add("d-none");
      emptyWrap.classList.remove("d-none");
    }
  }

  function clearSide(side) {
    if (side === "front") {
      state.frontBlob = null;
      state.frontDataUrl = null;
    } else {
      state.backBlob = null;
      state.backDataUrl = null;
    }
    const fileInput = document.getElementById(`${side}FileInput`);
    const camInput = document.getElementById(`${side}CameraInput`);
    if (fileInput) fileInput.value = "";
    if (camInput) camInput.value = "";
    updateSidePreview(side, null);
    extractBtn.disabled = !state.frontBlob;
  }

  function clearFieldErrors() {
    const saveErrAlert = document.getElementById("saveErrorAlert");
    if (saveErrAlert) saveErrAlert.classList.add("d-none");
    document.querySelectorAll(".is-invalid").forEach((el) => el.classList.remove("is-invalid"));
    document.querySelectorAll("[id^='err_']").forEach((el) => {
      el.textContent = "";
      el.classList.add("d-none");
    });
  }

  function resetScannerForNextCard() {
    clearSide("front");
    clearSide("back");
    state.ocrResult = null;
    state.scanId = null;
    state.images = { front_path: "", back_path: "" };
    state.contacts = [];
    state.phones = [];
    state.emails = [];
    state.materials = [];
    renderContactsRows();
    renderPhonesRows();
    renderEmailsRows();
    renderMaterialsRows();
    if (reviewForm) reviewForm.reset();
    document.querySelectorAll(".category-checkbox").forEach((cb) => (cb.checked = false));
    document.getElementById("ocrFallbackAlert").classList.add("d-none");
    document.getElementById("duplicateWarningBox").classList.add("d-none");
    document.getElementById("conflictWarningBox").classList.add("d-none");
    clearFieldErrors();
    stepReview.classList.add("d-none");
    stepCapture.classList.remove("d-none");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  ["front", "back"].forEach((side) => {
    const fileInput = document.getElementById(`${side}FileInput`);
    const camInput = document.getElementById(`${side}CameraInput`);
    const dropzone = document.getElementById(`${side}Dropzone`);
    const retakeBtn = document.getElementById(`${side}RetakeBtn`);
    const webcamBtn = document.getElementById(`${side}WebcamBtn`);

    if (fileInput) fileInput.addEventListener("change", (e) => handleSelectedFile(side, e.target.files[0]));
    if (camInput) camInput.addEventListener("change", (e) => handleSelectedFile(side, e.target.files[0]));
    if (retakeBtn) retakeBtn.addEventListener("click", () => clearSide(side));

    if (dropzone) {
      dropzone.addEventListener("click", (e) => {
        if (e.target.closest("button, label, input")) return;
        fileInput.click();
      });
      dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
      dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
      dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
          handleSelectedFile(side, e.dataTransfer.files[0]);
        }
      });
    }

    if (webcamBtn) webcamBtn.addEventListener("click", () => openWebcam(side));
  });

  async function openWebcam(side) {
    state.activeCameraSide = side;
    if (!isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      window.SmartBiz.showToast("Webcam requires HTTPS or localhost. Use file upload.", "warning");
      document.getElementById(`${side}FileInput`).click();
      return;
    }
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1600 }, height: { ideal: 1000 } },
        audio: false,
      });
      webcamVideo.srcObject = state.stream;
      webcamModal.show();
    } catch (err) {
      window.SmartBiz.showToast("Camera permission denied. Falling back to file upload.", "warning");
      document.getElementById(`${side}FileInput`).click();
    }
  }

  function stopWebcam() {
    if (state.stream) {
      state.stream.getTracks().forEach((t) => t.stop());
      state.stream = null;
    }
    if (webcamVideo) webcamVideo.srcObject = null;
  }

  if (webcamModalEl) webcamModalEl.addEventListener("hidden.bs.modal", stopWebcam);

  if (snapPhotoBtn) {
    snapPhotoBtn.addEventListener("click", () => {
      if (!webcamVideo.videoWidth) return;
      const canvas = document.createElement("canvas");
      canvas.width = webcamVideo.videoWidth;
      canvas.height = webcamVideo.videoHeight;
      canvas.getContext("2d").drawImage(webcamVideo, 0, 0);
      canvas.toBlob(
        async (blob) => {
          webcamModal.hide();
          await handleSelectedFile(state.activeCameraSide, blob);
        },
        "image/jpeg",
        JPEG_QUALITY
      );
    });
  }

  if (extractBtn) {
    extractBtn.addEventListener("click", async () => {
      if (!state.frontBlob || extractBtn.disabled) return;
      extractBtn.disabled = true;
      const fd = new FormData();
      fd.append("front_image", state.frontBlob, "front.jpg");
      if (state.backBlob) fd.append("back_image", state.backBlob, "back.jpg");

      window.SmartBiz.showLoading("Uploading card image...");
      const phase1Timer = setTimeout(() => {
        window.SmartBiz.showLoading("Running OCR & extracting supplier fields...");
      }, 450);
      const phase2Timer = setTimeout(() => {
        window.SmartBiz.showLoading("Classifying materials & checking duplicates...");
      }, 2200);

      try {
        const resp = await fetch("/scanner/extract", {
          method: "POST",
          headers: { "X-CSRFToken": window.SmartBiz.getCsrfToken() },
          body: fd,
        });
        const payload = await resp.json();
        if (!resp.ok || !payload.success) {
          throw new Error(payload?.error?.message || payload?.error || "Failed to extract card details.");
        }

        const data = payload.data;
        state.ocrResult = data;
        state.scanId = data.scan_id || null;
        state.images = data.fields?.images || { front_path: "", back_path: "" };
        populateReviewForm(data);
        stepCapture.classList.add("d-none");
        stepReview.classList.remove("d-none");
        window.scrollTo({ top: 0, behavior: "smooth" });
      } catch (err) {
        window.SmartBiz.showToast(err.message || "Upload error.", "danger");
      } finally {
        clearTimeout(phase1Timer);
        clearTimeout(phase2Timer);
        extractBtn.disabled = !state.frontBlob;
        window.SmartBiz.hideLoading();
      }
    });
  }

  // Rescan / Cancel never save anything
  if (backToCaptureBtn) {
    backToCaptureBtn.addEventListener("click", () => {
      stepReview.classList.add("d-none");
      stepCapture.classList.remove("d-none");
    });
  }

  if (discardScanBtn) {
    discardScanBtn.addEventListener("click", () => {
      resetScannerForNextCard();
      window.SmartBiz.showToast("Scan cancelled. Nothing was saved.", "info");
    });
  }

  function populateReviewForm(data) {
    clearFieldErrors();
    const fallbackAlert = document.getElementById("ocrFallbackAlert");
    const fallbackMsg = document.getElementById("ocrFallbackMsg");
    const status = data.extraction_status || (data.ocr_failed ? "ocr_failed" : "success");
    const statusMsg = data.status_message || "";

    fallbackAlert.classList.remove("alert-info", "alert-warning", "alert-danger", "alert-success", "d-none");
    if (status === "ocr_failed") {
      fallbackAlert.classList.add("alert-danger");
      fallbackMsg.textContent = statusMsg || "OCR extraction failed. Please enter the supplier details manually.";
    } else if (status === "partial") {
      fallbackAlert.classList.add("alert-warning");
      fallbackMsg.textContent = statusMsg || "Text extracted, but some fields could not be identified automatically.";
    } else if (statusMsg) {
      fallbackAlert.classList.add("alert-success");
      fallbackMsg.textContent = statusMsg;
    } else {
      fallbackAlert.classList.add("d-none");
    }

    document.getElementById("reviewFrontPreview").src = state.frontDataUrl || "";
    const backPreview = document.getElementById("reviewBackPreview");
    if (state.backDataUrl) {
      backPreview.src = state.backDataUrl;
      backPreview.classList.remove("d-none");
    } else {
      backPreview.classList.add("d-none");
    }

    const f = data.fields || {};
    const comp = f.company || {};
    const addr = f.address || {};
    const conf = data.confidence || {};
    const src = data.sources || {};

    const compInput = document.getElementById("field_company_name");
    const typeInput = document.getElementById("field_company_type");
    const gstInput = document.getElementById("field_gstin");
    const webInput = document.getElementById("field_website");
    const addrInput = document.getElementById("field_address_line");
    const cityInput = document.getElementById("field_city");
    const stateInput = document.getElementById("field_state");
    const pinInput = document.getElementById("field_pincode");
    const countryInput = document.getElementById("field_country");
    const mainCatInput = document.getElementById("field_main_category");

    compInput.value = comp.name || "";
    typeInput.value = comp.type || "";
    gstInput.value = comp.gstin || "";
    webInput.value = comp.website || "";
    addrInput.value = addr.line || "";
    cityInput.value = addr.city || "";
    stateInput.value = addr.state || "";
    pinInput.value = addr.pincode || "";
    countryInput.value = addr.country || "India";

    applyConfidenceBadge(document.getElementById("conf_company_name"), conf["company.name"], src["company.name"], compInput);
    applyConfidenceBadge(document.getElementById("conf_company_type"), conf["company.type"], src["company.type"], typeInput);
    applyConfidenceBadge(document.getElementById("conf_gstin"), conf["company.gstin"], src["company.gstin"], gstInput);
    applyConfidenceBadge(document.getElementById("conf_website"), conf["company.website"], src["company.website"], webInput);
    applyConfidenceBadge(document.getElementById("conf_address_line"), conf["address.line"], src["address.line"], addrInput);
    applyConfidenceBadge(document.getElementById("conf_city"), conf["address.city"], src["address.city"], cityInput);
    applyConfidenceBadge(document.getElementById("conf_state"), conf["address.state"], src["address.state"], stateInput);
    applyConfidenceBadge(document.getElementById("conf_pincode"), conf["address.pincode"], src["address.pincode"], pinInput);
    applyConfidenceBadge(document.getElementById("conf_contacts_0_name"), conf["contacts.0.name"], src["contacts.0.name"], null);
    applyConfidenceBadge(document.getElementById("conf_phones_0_raw"), conf["phones.0.raw"], src["phones.0.raw"], null);
    applyConfidenceBadge(document.getElementById("conf_emails_0_email"), conf["emails.0.email"], src["emails.0.email"], null);

    state.contacts = (f.contacts || []).map((c, idx) => ({
      name: c.name || "",
      designation: c.designation || "",
      is_primary: c.is_primary !== undefined ? Boolean(c.is_primary) : idx === 0,
    }));
    renderContactsRows();

    state.phones = (f.phones || []).map((p) => ({
      raw: p.raw || "",
      normalized: p.normalized || "",
      type: p.type || "mobile",
      contact_index: p.contact_index ?? 0,
      source: p.source || "front",
    }));
    renderPhonesRows();

    state.emails = (f.emails || []).map((e, idx) => ({
      email: e.email || "",
      is_primary: e.is_primary !== undefined ? Boolean(e.is_primary) : idx === 0,
      source: e.source || "front",
    }));
    renderEmailsRows();

    state.materials = (f.materials || []).map((m) => ({
      name: m.name || "",
      item_type: m.item_type || "product",
      category: m.category || "",
      subcategory: m.subcategory || "",
      evidence_text: m.evidence_text || "",
    }));
    renderMaterialsRows();

    const matchedCat = state.materials.find((m) => m.category)?.category || "";
    if (mainCatInput) mainCatInput.value = matchedCat;

    const selectedCats = new Set(data.category_ids || []);
    document.querySelectorAll(".category-checkbox").forEach((cb) => {
      cb.checked = selectedCats.has(cb.value);
    });

    // Front/Back conflicts
    const conflictBox = document.getElementById("conflictWarningBox");
    const conflictList = document.getElementById("conflictList");
    const conflicts = data.conflicts || {};
    if (conflictBox && conflictList) {
      const keys = Object.keys(conflicts);
      if (keys.length) {
        conflictList.innerHTML = keys
          .map((k) => {
            const pair = conflicts[k] || [];
            return `<li><strong>${esc(k.replace(/_/g, " "))}:</strong> Front="${esc(pair[0]?.value || "")}" vs Back="${esc(pair[1]?.value || "")}"</li>`;
          })
          .join("");
        conflictBox.classList.remove("d-none");
      } else {
        conflictBox.classList.add("d-none");
        conflictList.innerHTML = "";
      }
    }

    if (data.debug) {
      const origImg = document.getElementById("debugOrigFront");
      const procImg = document.getElementById("debugProcFront");
      const frontImgs = data.debug.debug_images?.front || {};
      if (origImg && frontImgs.original) {
        origImg.src = frontImgs.original;
        origImg.classList.remove("d-none");
      }
      if (procImg && frontImgs.processed) {
        procImg.src = frontImgs.processed;
        procImg.classList.remove("d-none");
      }
      const linesEl = document.getElementById("debugOcrLines");
      if (linesEl) {
        linesEl.textContent = JSON.stringify(
          { passes: data.debug.pass_comparison, lines: data.debug.ocr_lines },
          null,
          2
        );
      }
      const mergedEl = document.getElementById("debugMergedJson");
      if (mergedEl) mergedEl.textContent = JSON.stringify(data.debug.contract_fields, null, 2);
    }

    document.getElementById("rawTextFront").textContent = data.raw_text?.front || "(none)";
    document.getElementById("rawTextBack").textContent = data.raw_text?.back || "(none)";
    renderDuplicates(data.duplicates || [], false);
  }

  function renderDuplicates(duplicates, isFrom409 = false, retryMode = "view") {
    const box = document.getElementById("duplicateWarningBox");
    const list = document.getElementById("duplicateList");
    if (!duplicates.length) {
      box.classList.add("d-none");
      list.innerHTML = "";
      return;
    }

    const newComp = document.getElementById("field_company_name")?.value || "—";
    const newGst = document.getElementById("field_gstin")?.value || "—";

    box.classList.remove("d-none");
    list.innerHTML = duplicates
      .map((dup) => {
        const c = dup.contact || {};
        const sup = dup.supplier || {};
        const name = sup.company?.name || c.company_name || "—";
        const phone = sup.phones?.[0]?.raw || c.primary_mobile || "—";
        const gst = sup.company?.gstin || c.gst_number || "No GST";
        return `
          <div class="border rounded p-2 mb-2 bg-white">
            <div class="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-1">
              <span class="badge text-bg-danger">${esc(dup.reason)} (${Math.round((dup.score || 1) * 100)}%)</span>
            </div>
            <div class="row g-2 small">
              <div class="col-md-6">
                <div class="text-muted fw-semibold">Existing Supplier</div>
                <div><strong>${esc(name)}</strong></div>
                <div>${esc(phone)} &middot; ${esc(gst)}</div>
              </div>
              <div class="col-md-6 border-start">
                <div class="text-muted fw-semibold">Current Scanned</div>
                <div><strong>${esc(newComp)}</strong></div>
                <div>${esc(newGst)}</div>
              </div>
            </div>
          </div>`;
      })
      .join("");

    const saveAnywayBtn = document.getElementById("saveAnywayBtn");
    if (saveAnywayBtn) {
      saveAnywayBtn.onclick = () => {
        submitConfirmedSupplier(retryMode, true);
      };
    }

    const cancelDupBtn = document.getElementById("cancelDuplicateBtn");
    if (cancelDupBtn) {
      cancelDupBtn.onclick = () => {
        box.classList.add("d-none");
        if (isFrom409) {
          window.SmartBiz.showToast("Save cancelled. Review or edit before saving.", "info");
        }
      };
    }
  }

  function buildSavePayload(forceCreate = false) {
    syncContactsFromDom();
    syncPhonesFromDom();
    syncEmailsFromDom();
    syncMaterialsFromDom();

    const selectedCategoryIds = Array.from(document.querySelectorAll(".category-checkbox:checked")).map(
      (cb) => cb.value
    );

    return {
      company: {
        name: document.getElementById("field_company_name").value.trim(),
        type: document.getElementById("field_company_type").value.trim(),
        website: document.getElementById("field_website").value.trim(),
        gstin: document.getElementById("field_gstin").value.trim().toUpperCase(),
      },
      address: {
        line: document.getElementById("field_address_line").value.trim(),
        city: document.getElementById("field_city").value.trim(),
        state: document.getElementById("field_state").value.trim(),
        pincode: document.getElementById("field_pincode").value.trim(),
        country: document.getElementById("field_country").value.trim() || "India",
      },
      main_category: document.getElementById("field_main_category")?.value.trim() || "",
      category_ids: selectedCategoryIds,
      notes: document.getElementById("field_notes")?.value.trim() || "",
      contacts: state.contacts.filter((c) => c.name || c.designation),
      phones: state.phones.filter((p) => p.raw),
      emails: state.emails.filter((e) => e.email),
      materials: state.materials.filter((m) => m.name),
      images: {
        front_path: state.images.front_path || "",
        back_path: state.images.back_path || "",
      },
      ocr: {
        scan_id: state.scanId,
        raw_text_front: state.ocrResult?.raw_text?.front || "",
        raw_text_back: state.ocrResult?.raw_text?.back || "",
        confidence: state.ocrResult?.confidence || {},
        ocr_engine: state.ocrResult?.engine || "manual",
        avg_confidence: state.ocrResult?.avg_confidence || 0,
      },
      force_create: Boolean(forceCreate),
    };
  }

  function showServerFieldErrors(fieldsMap) {
    if (!fieldsMap) return;
    if (fieldsMap["company.name"]) {
      const inp = document.getElementById("field_company_name");
      const err = document.getElementById("err_company_name");
      inp?.classList.add("is-invalid");
      if (err) {
        err.textContent = fieldsMap["company.name"];
        err.classList.remove("d-none");
      }
    }
    if (fieldsMap["company.gstin"]) {
      const inp = document.getElementById("field_gstin");
      const err = document.getElementById("err_gstin");
      inp?.classList.add("is-invalid");
      if (err) {
        err.textContent = fieldsMap["company.gstin"];
        err.classList.remove("d-none");
      }
    }
    Object.entries(fieldsMap).forEach(([key, msg]) => {
      if (key.startsWith("phones.")) {
        const idx = Number(key.split(".")[1]);
        const row = phonesRowsContainer?.querySelectorAll(".phone-row")[idx];
        if (row) {
          row.querySelector(".phone-raw")?.classList.add("is-invalid");
          const errEl = row.querySelector(".phone-err");
          if (errEl) {
            errEl.textContent = msg;
            errEl.classList.remove("d-none");
          }
        }
      } else if (key.startsWith("emails.")) {
        const idx = Number(key.split(".")[1]);
        const row = emailsRowsContainer?.querySelectorAll(".email-row")[idx];
        if (row) {
          row.querySelector(".email-addr")?.classList.add("is-invalid");
          const errEl = row.querySelector(".email-err");
          if (errEl) {
            errEl.textContent = msg;
            errEl.classList.remove("d-none");
          }
        }
      }
    });
  }

  async function submitConfirmedSupplier(mode, forceCreate = false) {
    clearFieldErrors();
    const payload = buildSavePayload(forceCreate);

    if (saveAndViewBtn) saveAndViewBtn.disabled = true;
    if (saveAndNextBtn) saveAndNextBtn.disabled = true;
    window.SmartBiz.showLoading("Saving supplier details...");

    try {
      const resp = await fetch("/api/suppliers", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-CSRFToken": window.SmartBiz.getCsrfToken(),
        },
        body: JSON.stringify(payload),
      });
      const result = await resp.json();

      if (resp.status === 409 && result.data?.duplicates?.length) {
        renderDuplicates(result.data.duplicates, true, mode);
        window.SmartBiz.showToast("Duplicate supplier detected. Choose 'Save as new anyway' or 'Cancel'.", "warning");
        document.getElementById("duplicateWarningBox")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
        return;
      }

      if (!resp.ok || !result.success) {
        const errMsg = result?.error?.message || "Failed to save supplier.";
        showServerFieldErrors(result?.error?.fields);
        const saveErrAlert = document.getElementById("saveErrorAlert");
        const saveErrMsg = document.getElementById("saveErrorMsg");
        if (saveErrAlert && saveErrMsg) {
          saveErrMsg.textContent = errMsg;
          saveErrAlert.classList.remove("d-none");
        }
        window.SmartBiz.showToast(errMsg, "danger");
        return;
      }

      if (todayScanCount) {
        const cur = Number(todayScanCount.textContent || "0");
        if (Number.isFinite(cur)) todayScanCount.textContent = String(cur + 1);
      }

      window.SmartBiz.showToast("Supplier saved successfully!", "success");
      if (mode === "next") {
        resetScannerForNextCard();
      } else {
        const contactsUrl = reviewForm?.dataset.contactsUrl || "/contacts/";
        window.location.href = contactsUrl;
      }
    } catch (err) {
      const msg = err.message || "Network error while saving supplier.";
      const saveErrAlert = document.getElementById("saveErrorAlert");
      const saveErrMsg = document.getElementById("saveErrorMsg");
      if (saveErrAlert && saveErrMsg) {
        saveErrMsg.textContent = msg;
        saveErrAlert.classList.remove("d-none");
      }
      window.SmartBiz.showToast(msg, "danger");
    } finally {
      if (saveAndViewBtn) saveAndViewBtn.disabled = false;
      if (saveAndNextBtn) saveAndNextBtn.disabled = false;
      window.SmartBiz.hideLoading();
    }
  }

  if (saveAndViewBtn) saveAndViewBtn.addEventListener("click", () => submitConfirmedSupplier("view", false));
  if (saveAndNextBtn) saveAndNextBtn.addEventListener("click", () => submitConfirmedSupplier("next", false));

  renderContactsRows();
  renderPhonesRows();
  renderEmailsRows();
  renderMaterialsRows();
});
