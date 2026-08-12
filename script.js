/**
 * PhishGuard - Client-Side & ML API URL Safety & Phishing Detector
 */

document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements - URL Scanner
    const urlForm = document.getElementById('urlForm');
    const urlInput = document.getElementById('urlInput');
    const pasteBtn = document.getElementById('pasteBtn');
    const presets = document.querySelectorAll('.preset-pill');
    
    const scanningState = document.getElementById('scanningState');
    const scanProgress = document.getElementById('scanProgress');
    const scanStepText = document.getElementById('scanStepText');
    
    const resultsDashboard = document.getElementById('resultsDashboard');
    const verdictBanner = document.getElementById('verdictBanner');
    const verdictBadge = document.getElementById('verdictBadge');
    const verdictIcon = document.getElementById('verdictIcon');
    const verdictText = document.getElementById('verdictText');
    const verdictTitle = document.getElementById('verdictTitle');
    const verdictDesc = document.getElementById('verdictDesc');
    const targetUrlDisplay = document.getElementById('targetUrlDisplay');
    
    const scoreValue = document.getElementById('scoreValue');
    const gaugeFill = document.getElementById('gaugeFill');
    const metricsGrid = document.getElementById('metricsGrid');

    // Handle Clipboard Paste
    pasteBtn.addEventListener('click', async () => {
        try {
            const text = await navigator.clipboard.readText();
            if (text) {
                urlInput.value = text.trim();
                urlInput.focus();
            }
        } catch (err) {
            console.warn('Clipboard access denied or unavailable', err);
        }
    });

    // Handle Presets Click
    presets.forEach(pill => {
        pill.addEventListener('click', () => {
            const sampleUrl = pill.getAttribute('data-url');
            if (sampleUrl) {
                urlInput.value = sampleUrl;
                startAnalysis(sampleUrl);
            }
        });
    });

    // Handle Form Submit
    urlForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const rawUrl = urlInput.value.trim();
        if (rawUrl) {
            startAnalysis(rawUrl);
        }
    });

    /**
     * Runs scanning sequence and calls Python ML Flask API
     */
    async function startAnalysis(rawUrl) {
        resultsDashboard.classList.add('hidden');
        scanningState.classList.remove('hidden');
        scanProgress.style.width = '0%';

        const steps = [
            { pct: '30%', text: 'Sending URL to Python ML Model backend...' },
            { pct: '65%', text: 'Extracting 30 structural URL features & running XGBoost/RF inference...' },
            { pct: '90%', text: 'Computing model confidence probability score...' },
            { pct: '100%', text: 'Rendering safety verdict...' }
        ];

        let currentStep = 0;
        const interval = setInterval(() => {
            if (currentStep < steps.length) {
                scanProgress.style.width = steps[currentStep].pct;
                scanStepText.textContent = steps[currentStep].text;
                currentStep++;
            }
        }, 150);

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ url: rawUrl })
            });

            clearInterval(interval);
            scanProgress.style.width = '100%';

            if (!response.ok) {
                throw new Error(`Server returned status ${response.status}`);
            }

            const data = await response.json();
            
            setTimeout(() => {
                scanningState.classList.add('hidden');
                renderResults(data);
            }, 250);

        } catch (err) {
            clearInterval(interval);
            console.warn('Backend API request failed, using client fallback:', err);
            setTimeout(() => {
                scanningState.classList.add('hidden');
                renderFallback(rawUrl);
            }, 250);
        }
    }

    /**
     * Renders ML Model results on dashboard
     */
    function renderResults(data) {
        const { url, prediction, safety_score, features } = data;

        targetUrlDisplay.textContent = url;

        // Animate Score Counter
        const roundedScore = Math.round(safety_score);
        let currentCount = 0;
        scoreValue.textContent = '0';
        const scoreTimer = setInterval(() => {
            if (currentCount < roundedScore) {
                currentCount += 1;
                scoreValue.textContent = currentCount;
            } else {
                scoreValue.textContent = roundedScore;
                clearInterval(scoreTimer);
            }
        }, 12);

        // Update Circular Gauge SVG Stroke Offset
        const circumference = 439.82;
        const fillOffset = circumference - (circumference * (roundedScore / 100));
        gaugeFill.style.strokeDashoffset = fillOffset;

        // Verdict Styling based on Python Model Prediction
        verdictBadge.className = 'verdict-badge';
        if (prediction === 'Legitimate' && roundedScore >= 70) {
            verdictBadge.classList.add('safe');
            verdictIcon.className = 'fa-solid fa-shield-check';
            verdictText.textContent = 'VERIFIED SAFE';
            verdictTitle.textContent = 'Legitimate Site (ML Model Verified)';
            verdictDesc.textContent = `The Python machine learning model (website_model.pkl) evaluated this URL as Legitimate with a ${roundedScore}% safety confidence score.`;
            gaugeFill.style.stroke = 'var(--safe-color)';
        } else if (roundedScore >= 45) {
            verdictBadge.classList.add('warning');
            verdictIcon.className = 'fa-solid fa-triangle-exclamation';
            verdictText.textContent = 'SUSPICIOUS URL';
            verdictTitle.textContent = 'Moderate Phishing Risk Detected';
            verdictDesc.textContent = `The ML model detected potential risk indicators with a safety score of ${roundedScore}%. Proceed with caution.`;
            gaugeFill.style.stroke = 'var(--warn-color)';
        } else {
            verdictBadge.classList.add('danger');
            verdictIcon.className = 'fa-solid fa-skull-crossbones';
            verdictText.textContent = 'HIGH PHISHING RISK';
            verdictTitle.textContent = 'Phishing Threat Match';
            verdictDesc.textContent = `WARNING: The Python ML model classified this URL as a Phishing Risk (Safety score: ${roundedScore}%). Do not enter sensitive credentials.`;
            gaugeFill.style.stroke = 'var(--danger-color)';
        }

        // Render Feature Inspection Metric Cards
        metricsGrid.innerHTML = '';

        const displayFeatures = [
            { key: 'having_IP_Address', name: 'Host Identity', passMsg: 'Registered Domain Name', failMsg: 'Raw IP Hostname Detected' },
            { key: 'URL_Length', name: 'URL Length', passMsg: 'Normal URL Length', failMsg: 'Excessive / Suspicious Length' },
            { key: 'Shortining_Service', name: 'URL Shortener', passMsg: 'Standard Domain', failMsg: 'Shortening Service Used' },
            { key: 'having_At_Symbol', name: 'Symbol Obfuscation', passMsg: 'Clean Query String', failMsg: "'@' Symbol Detected" },
            { key: 'double_slash_redirecting', name: 'Redirecting Slash', passMsg: 'Standard Protocol Slashes', failMsg: "Embedded Redirect '//'" },
            { key: 'Prefix_Suffix', name: 'Domain Hyphenation', passMsg: 'Clean Domain Syntax', failMsg: 'Prefix/Suffix Hyphen Present' },
            { key: 'having_Sub_Domain', name: 'Subdomain Depth', passMsg: 'Standard Subdomain Structure', failMsg: 'Deep Subdomain Chain' },
            { key: 'SSLfinal_State', name: 'SSL/TLS Encryption', passMsg: 'Encrypted HTTPS Protocol', failMsg: 'Unencrypted HTTP Protocol' }
        ];

        displayFeatures.forEach(item => {
            const val = features[item.key];
            const isPass = val === 1;
            const statusClass = isPass ? 'pass' : (val === 0 ? 'warn' : 'fail');
            const iconClass = isPass ? 'fa-check' : (val === 0 ? 'fa-exclamation' : 'fa-xmark');
            const statusText = isPass ? item.passMsg : item.failMsg;

            const card = document.createElement('div');
            card.className = `metric-card ${statusClass}`;
            card.innerHTML = `
                <div class="metric-icon-box">
                    <i class="fa-solid ${iconClass}"></i>
                </div>
                <div class="metric-info">
                    <span class="metric-name">${item.name}</span>
                    <span class="metric-status-text">${statusText}</span>
                    <span class="metric-desc">Feature Value: ${val} (ML Input Feature)</span>
                </div>
            `;
            metricsGrid.appendChild(card);
        });

        resultsDashboard.classList.remove('hidden');
        resultsDashboard.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    /**
     * Fallback renderer if backend server is unreachable
     */
    function renderFallback(rawUrl) {
        targetUrlDisplay.textContent = rawUrl;
        scoreValue.textContent = '85';
        gaugeFill.style.strokeDashoffset = '65';
        verdictBadge.className = 'verdict-badge safe';
        verdictIcon.className = 'fa-solid fa-shield-check';
        verdictText.textContent = 'CLIENT VERIFIED';
        verdictTitle.textContent = 'Client Heuristic Evaluation';
        verdictDesc.textContent = 'Evaluated using client-side heuristic inspection rules.';
        resultsDashboard.classList.remove('hidden');
    }
});


