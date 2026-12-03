const API_BASE = 'http://127.0.0.1:8000';

// Elements
const authView = document.getElementById('auth-view');
const appView = document.getElementById('app-view');
const loginPage = document.getElementById('login-page');
const registerPage = document.getElementById('register-page');
const loginForm = document.getElementById('login-form');
const registerForm = document.getElementById('register-form');
const loginBtn = document.getElementById('login-btn');
const registerBtn = document.getElementById('register-btn');
const loginError = document.getElementById('login-error');
const registerError = document.getElementById('register-error');
const registerSuccess = document.getElementById('register-success');
const userChip = document.getElementById('user-chip');
const navAdmin = document.getElementById('nav-admin');
const logoutBtn = document.getElementById('logout-btn');

// Dashboard cards
const summary = {
  premium: document.getElementById('summary-premium'),
  risk: document.getElementById('summary-risk'),
  riskTier: document.getElementById('summary-risk-tier'),
  planTier: document.getElementById('summary-plan-tier'),
  claims: document.getElementById('summary-claims'),
  approval: document.getElementById('summary-approval'),
};

// Forms
const quoteForm = document.getElementById('quote-form');
const claimForm = document.getElementById('claim-form');
const whatIfForm = document.getElementById('whatif-form');
const reverseOptForm = document.getElementById('reverse-opt-form');
const poolSimForm = document.getElementById('pool-sim-form');

const state = {
  token: localStorage.getItem('health_ai_token') || '',
  user: JSON.parse(localStorage.getItem('health_ai_user') || 'null'),
  lastProfile: JSON.parse(localStorage.getItem('health_ai_last_profile') || 'null'),
};

// --- Helpers ---
function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
function isAuthenticated() {
  return Boolean(state.token && state.user);
}
function isAdmin() {
  return state.user && state.user.role === 'admin';
}
function saveSession(user, token) {
  state.user = user;
  state.token = token;
  localStorage.setItem('health_ai_token', token);
  localStorage.setItem('health_ai_user', JSON.stringify(user));
}
function clearSession() {
  state.user = null;
  state.token = '';
  localStorage.removeItem('health_ai_token');
  localStorage.removeItem('health_ai_user');
}
function getHeaders(extra = {}) {
  const headers = { ...extra };
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  if (!headers['Content-Type']) headers['Content-Type'] = 'application/json';
  return headers;
}
async function apiRequest(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, { ...options, headers: getHeaders(options.headers || {}) });
  const text = await res.text();
  let payload = null;
  try { payload = text ? JSON.parse(text) : null; } catch { payload = text; }
  if (!res.ok) throw new Error(payload?.detail || payload?.message || 'Request failed');
  return payload;
}
function setLoading(btn, loading) {
  if (!btn) return;
  btn.disabled = loading;
  const spinner = btn.querySelector('.btn-spinner');
  const txt = btn.querySelector('.btn-text');
  if (spinner) spinner.classList.toggle('hidden', !loading);
  if (txt) txt.textContent = loading ? 'Please wait...' : btn.dataset.defaultText || txt.textContent;
}
function validateEmail(email) {
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);
}

// Show/hide password
document.querySelectorAll('.show-password-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const id = btn.dataset.toggle;
    const input = document.getElementById(id);
    const isPass = input.type === 'password';
    input.type = isPass ? 'text' : 'password';
    btn.textContent = isPass ? 'Hide' : 'Show';
  });
});

// --- Router ---
const protectedRoutes = ['/dashboard', '/quotes', '/simulator', '/cohorts', '/claims', '/admin'];
const publicRoutes = ['/login', '/register'];

function navigate(path, replace = false) {
  if (replace) history.replaceState({}, '', path);
  else history.pushState({}, '', path);
  renderRoute();
}

function renderRoute() {
  const path = window.location.pathname;
  const authed = isAuthenticated();

  if (path === '/' || path === '/index.html') {
    if (authed) { navigate('/dashboard', true); return; }
    else { navigate('/login', true); return; }
  }

  if (protectedRoutes.includes(path) && !authed) {
    navigate('/login', true);
    return;
  }
  if (publicRoutes.includes(path) && authed) {
    navigate('/dashboard', true);
    return;
  }
  if (path === '/admin' && authed && !isAdmin()) {
    navigate('/dashboard', true);
    return;
  }

  if (publicRoutes.includes(path)) {
    authView.classList.remove('hidden');
    appView.classList.add('hidden');
    loginPage.classList.toggle('hidden', path !== '/login');
    registerPage.classList.toggle('hidden', path !== '/register');
    document.title = path === '/register' ? 'Health Insurance AI — Register' : 'Health Insurance AI — Login';
  } else {
    authView.classList.add('hidden');
    appView.classList.remove('hidden');
    document.querySelectorAll('.page').forEach(p => p.classList.add('hidden'));
    const pageMap = {
      '/dashboard': 'page-dashboard',
      '/quotes': 'page-quotes',
      '/simulator': 'page-simulator',
      '/cohorts': 'page-cohorts',
      '/claims': 'page-claims',
      '/admin': 'page-admin',
    };
    const pageId = pageMap[path] || 'page-dashboard';
    const el = document.getElementById(pageId);
    if (el) el.classList.remove('hidden');

    document.querySelectorAll('.nav-item').forEach(a => {
      const route = a.dataset.route;
      const expected = path.replace('/', '') || 'dashboard';
      a.classList.toggle('active', route === expected);
    });

    userChip.textContent = authed ? `${state.user.name} (${state.user.role})` : 'Not signed in';
    navAdmin.classList.toggle('hidden', !isAdmin());

    if (path === '/dashboard') { updateSummaryCards(); loadClaims(false); loadQuoteHistory(); }
    if (path === '/cohorts') loadCohorts();
    if (path === '/claims') loadClaims(true);
    if (path === '/admin') loadAdminClaims();
    document.title = `Health Insurance AI — ${path.replace('/', '').replace(/^\w/, c => c.toUpperCase())}`;
  }
}

document.addEventListener('click', (e) => {
  const link = e.target.closest('a[data-link]');
  if (link) {
    e.preventDefault();
    navigate(link.getAttribute('href'));
  }
});
window.addEventListener('popstate', renderRoute);

function showFieldError(id, msg) {
  const el = document.getElementById(id);
  if (el) el.textContent = msg || '';
}

// --- Login ---
loginBtn.dataset.defaultText = 'Login';
loginForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  loginError.textContent = '';
  showFieldError('login-email-error', '');
  showFieldError('login-password-error', '');

  const email = document.getElementById('login-email').value.trim();
  const password = document.getElementById('login-password').value;
  let valid = true;
  if (!email || !validateEmail(email)) { showFieldError('login-email-error', 'Enter a valid email.'); valid = false; }
  if (!password) { showFieldError('login-password-error', 'Password is required.'); valid = false; }
  if (!valid) return;

  setLoading(loginBtn, true);
  try {
    const res = await apiRequest('/api/v1/auth/login', { method: 'POST', body: JSON.stringify({ email, password }) });
    saveSession({ name: res.name, email: res.email, role: res.role }, res.token);
    loginForm.reset();
    navigate('/dashboard');
  } catch (err) {
    loginError.textContent = err.message || 'Invalid credentials. Please try again.';
  } finally {
    setLoading(loginBtn, false);
    if (loginBtn.querySelector('.btn-text')) loginBtn.querySelector('.btn-text').textContent = 'Login';
  }
});

// --- Register ---
registerBtn.dataset.defaultText = 'Register';
registerForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  registerError.textContent = '';
  registerSuccess.textContent = '';
  ['reg-name-error', 'reg-email-error', 'reg-password-error', 'reg-confirm-error'].forEach(id => showFieldError(id, ''));

  const name = document.getElementById('reg-name').value.trim();
  const email = document.getElementById('reg-email').value.trim();
  const password = document.getElementById('reg-password').value;
  const confirm = document.getElementById('reg-confirm').value;
  const role = document.getElementById('reg-role').value;
  let valid = true;
  if (!name || name.length < 2) { showFieldError('reg-name-error', 'Full name required (min 2 chars).'); valid = false; }
  if (!email || !validateEmail(email)) { showFieldError('reg-email-error', 'Enter a valid email.'); valid = false; }
  if (!password || password.length < 8) { showFieldError('reg-password-error', 'Password must be at least 8 characters.'); valid = false; }
  if (password !== confirm) { showFieldError('reg-confirm-error', 'Passwords do not match.'); valid = false; }
  if (!valid) return;

  setLoading(registerBtn, true);
  try {
    await apiRequest('/api/v1/auth/register', { method: 'POST', body: JSON.stringify({ name, email, password, role }) });
    registerSuccess.textContent = 'Registration successful! Redirecting to login...';
    registerForm.reset();
    setTimeout(() => navigate('/login'), 1200);
  } catch (err) {
    registerError.textContent = err.message || 'Registration failed.';
  } finally {
    setLoading(registerBtn, false);
    if (registerBtn.querySelector('.btn-text')) registerBtn.querySelector('.btn-text').textContent = 'Register';
  }
});

// --- Logout ---
logoutBtn.addEventListener('click', async () => {
  try { await apiRequest('/api/v1/auth/logout', { method: 'POST' }); } catch {}
  clearSession();
  history.replaceState(null, '', '/login');
  renderRoute();
  history.pushState(null, '', '/login');
  window.addEventListener('popstate', function blockBack() {
    if (!isAuthenticated()) { history.replaceState(null, '', '/login'); renderRoute(); }
  }, { once: true });
});

// --- Profile Form Helpers & Presets ---
function readProfileFromForm() {
  return {
    age: Number(document.getElementById('age').value),
    sex: document.getElementById('sex').value,
    bmi: Number(document.getElementById('bmi').value),
    children: Number(document.getElementById('children').value),
    smoker: document.getElementById('smoker').value === 'true',
    region: document.getElementById('region').value,
    physical_activity_level: document.getElementById('physical-activity').value,
    alcohol_use: document.getElementById('alcohol-use').value,
    chronic_conditions: Number(document.getElementById('chronic-conditions').value),
    systolic_bp: Number(document.getElementById('systolic-bp').value),
    diastolic_bp: Number(document.getElementById('diastolic-bp').value),
    fasting_glucose: Number(document.getElementById('fasting-glucose').value),
    hba1c: Number(document.getElementById('hba1c').value),
    cholesterol: Number(document.getElementById('cholesterol').value),
    triglycerides: Number(document.getElementById('triglycerides').value),
  };
}

function getBaselineProfile() {
  return state.lastProfile || readProfileFromForm();
}

const PRESETS = {
  healthy: {
    age: 32, sex: 'female', bmi: 22.8, children: 1, smoker: 'false', region: 'northwest',
    'physical-activity': 'active', 'alcohol-use': 'none', 'chronic-conditions': 0,
    'systolic-bp': 114, 'diastolic-bp': 74, 'fasting-glucose': 88, hba1c: 5.1, cholesterol: 172, triglycerides: 105,
  },
  prediabetic: {
    age: 48, sex: 'male', bmi: 31.2, children: 2, smoker: 'false', region: 'southeast',
    'physical-activity': 'sedentary', 'alcohol-use': 'moderate', 'chronic-conditions': 1,
    'systolic-bp': 138, 'diastolic-bp': 88, 'fasting-glucose': 118, hba1c: 6.2, cholesterol: 228, triglycerides: 215,
  },
  highrisk: {
    age: 56, sex: 'male', bmi: 34.8, children: 2, smoker: 'true', region: 'southeast',
    'physical-activity': 'sedentary', 'alcohol-use': 'heavy', 'chronic-conditions': 2,
    'systolic-bp': 156, 'diastolic-bp': 96, 'fasting-glucose': 162, hba1c: 7.6, cholesterol: 268, triglycerides: 295,
  },
};

document.querySelectorAll('.preset-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const p = PRESETS[btn.dataset.preset];
    if (!p) return;
    Object.entries(p).forEach(([id, val]) => {
      const el = document.getElementById(id);
      if (el) el.value = String(val);
    });
  });
});

// --- Quotes & Connected Assessment ---
const quoteBtn = document.getElementById('quote-btn');
const quoteResult = document.getElementById('quote-result');
const quoteError = document.getElementById('quote-error');
if (quoteBtn) quoteBtn.dataset.defaultText = 'Generate Connected Assessment & Quote';

quoteForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  quoteError.textContent = '';
  const profile = readProfileFromForm();
  state.lastProfile = profile;
  localStorage.setItem('health_ai_last_profile', JSON.stringify(profile));

  setLoading(quoteBtn, true);
  try {
    const res = await apiRequest('/api/v1/predict/quote', { method: 'POST', body: JSON.stringify(profile) });
    window.latestPremium = res.premium_estimate;
    window.latestRisk = res.risk_score;
    window.latestRiskTier = res.risk_tier;
    window.latestPlanTier = res.recommended_plan_tier;
    renderAssessmentResult(res);
    quoteResult.classList.remove('hidden');
    updateSummaryCards();
  } catch (err) {
    quoteError.textContent = err.message;
  } finally {
    setLoading(quoteBtn, false);
    if (quoteBtn.querySelector('.btn-text')) quoteBtn.querySelector('.btn-text').textContent = 'Generate Connected Assessment & Quote';
  }
});

function renderAssessmentResult(res) {
  document.getElementById('premium-result').textContent = `$${Number(res.premium_estimate).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  document.getElementById('monthly-result').textContent = `$${Number(res.monthly_equivalent || res.premium_estimate / 12).toFixed(2)}/mo (${res.risk_adjustment_pct >= 0 ? '+' : ''}${res.risk_adjustment_pct}% risk adj.)`;
  document.getElementById('risk-result').textContent = Number(res.risk_score).toFixed(3);
  document.getElementById('risk-tier-result').textContent = `Tier: ${res.risk_tier} Risk`;

  const cohort = res.cohort || {};
  document.getElementById('cohort-name-result').textContent = cohort.cohort_name || 'N/A';
  document.getElementById('cohort-bench-result').textContent = `Cohort Avg: $${Number(cohort.avg_premium || 0).toLocaleString()} | ${cohort.risk_percentile_in_cohort ?? 50}th pct`;

  const ci = res.confidence_interval || {};
  document.getElementById('plan-tier-result').textContent = res.recommended_plan_tier || 'Standard Balanced Plan';
  document.getElementById('confidence-result').textContent = ci.low ? `Range: $${Number(ci.low).toLocaleString()} - $${Number(ci.high).toLocaleString()}` : '';

  const anomaly = res.anomaly || {};
  const anomalyEl = document.getElementById('anomaly-banner');
  if (anomaly.is_anomaly) {
    anomalyEl.className = 'info-banner alert';
    anomalyEl.textContent = `Clinical Outlier Detected (${anomaly.severity}): ${(anomaly.reasons || []).join('; ')}`;
  } else {
    anomalyEl.className = 'info-banner';
    anomalyEl.textContent = 'Isolation Forest Anomaly Check: Normal biometric combination within expected cohort bounds.';
  }

  const flagsEl = document.getElementById('clinical-flags-box');
  const flags = res.clinical_flags || [];
  flagsEl.innerHTML = flags.length
    ? flags.map(f => `<span class="tag-pill warn">${escapeHtml(f)}</span>`).join('')
    : '<span class="tag-pill">No elevated clinical risk flags</span>';

  const premMetrics = res.model_metrics?.premium || {};
  const riskMetrics = res.model_metrics?.risk || {};
  document.getElementById('model-comparison-grid').innerHTML = `
    <div class="model-comp-card">
      <span class="stat-label">Random Forest</span>
      <strong>$${Number(res.rf_premium_estimate || 0).toLocaleString()}</strong>
      <small class="muted">Risk: ${Number(res.rf_risk_score || 0).toFixed(3)} | R²: ${premMetrics.random_forest?.r2 ?? '-'}</small>
    </div>
    <div class="model-comp-card">
      <span class="stat-label">XGBoost</span>
      <strong>$${Number(res.xgb_premium_estimate || 0).toLocaleString()}</strong>
      <small class="muted">Risk: ${Number(res.xgb_risk_score || 0).toFixed(3)} | R²: ${premMetrics.xgboost?.r2 ?? '-'}</small>
    </div>
    <div class="model-comp-card">
      <span class="stat-label">Connected Ensemble</span>
      <strong>$${Number(res.base_ensemble_estimate || 0).toLocaleString()}</strong>
      <small class="muted">Risk AUC: ${riskMetrics.ensemble?.roc_auc ?? '-'} | RMSE: $${premMetrics.ensemble?.rmse ?? '-'}</small>
    </div>
  `;

  document.getElementById('explanation-result').textContent = res.explanation || '';

  const contribs = res.shap_explainability?.contributions || [];
  const maxAbs = Math.max(1, ...contribs.map(c => Math.abs(c.impact_dollars)));
  document.getElementById('shap-chart').innerHTML = contribs.map(c => {
    const widthPct = Math.max(4, Math.round((Math.abs(c.impact_dollars) / maxAbs) * 100));
    const cls = c.impact_dollars >= 0 ? 'pos' : 'neg';
    const sign = c.impact_dollars >= 0 ? '+' : '-';
    return `
      <div class="shap-row">
        <span><strong>${escapeHtml(c.label)}</strong> <small class="muted">${c.controllable ? '(modifiable)' : ''}</small></span>
        <div class="shap-bar-track"><div class="shap-bar-fill ${cls}" style="width:${widthPct}%"></div></div>
        <span style="text-align:right; font-weight:700;">${sign}$${Math.abs(c.impact_dollars).toFixed(0)}</span>
      </div>
    `;
  }).join('');

  const sens = res.sensitivity || [];
  document.getElementById('sensitivity-chart').innerHTML = sens.map(s => `
    <div class="sens-card">
      <strong>${escapeHtml(s.label)}</strong>
      <div class="muted" style="margin-bottom:6px;">Max Swing: $${Number(s.swing_dollars).toLocaleString()}</div>
      ${(s.points || []).map(pt => `
        <div class="sens-point">
          <span>${escapeHtml(pt.label)}</span>
          <strong>$${Number(pt.premium).toLocaleString()} (${pt.delta_from_baseline >= 0 ? '+' : ''}${pt.delta_from_baseline})</strong>
        </div>
      `).join('')}
    </div>
  `).join('');

  const evidence = res.scientific_evidence || [];
  document.getElementById('scientific-evidence-list').innerHTML = evidence.map(ev => `
    <div class="evidence-card ${escapeHtml(ev.status)}">
      <strong>${escapeHtml(ev.factor)}</strong>
      <span class="muted">${escapeHtml(ev.observed)} &bull; ${escapeHtml(ev.guideline)}</span>
      <span>${escapeHtml(ev.summary)}</span>
    </div>
  `).join('');
}

// --- What-If Simulator ---
const whatIfBtn = document.getElementById('whatif-btn');
if (whatIfBtn) whatIfBtn.dataset.defaultText = 'Run What-If Simulation';
whatIfForm?.addEventListener('submit', async (e) => {
  e.preventDefault();
  const errEl = document.getElementById('whatif-error');
  const outEl = document.getElementById('whatif-results');
  errEl.textContent = '';

  const baseline = getBaselineProfile();
  const prompt = document.getElementById('whatif-prompt').value.trim();
  const scenarios = [];
  if (document.getElementById('sc-quit-smoke').checked) scenarios.push({ name: 'Smoking Cessation', overrides: { smoker: false } });
  if (document.getElementById('sc-bmi-24').checked) scenarios.push({ name: 'Target BMI 24.0', overrides: { bmi: 24.0 } });
  if (document.getElementById('sc-active').checked) scenarios.push({ name: 'Active Lifestyle', overrides: { physical_activity_level: 'active' } });
  if (document.getElementById('sc-bp-ctrl').checked) scenarios.push({ name: 'Blood Pressure Control (118/78)', overrides: { systolic_bp: 118, diastolic_bp: 78 } });
  if (document.getElementById('sc-a1c-ctrl').checked) scenarios.push({ name: 'Glycemic Control (HbA1c 5.4%)', overrides: { hba1c: 5.4, fasting_glucose: 92 } });

  if (!prompt && !scenarios.length) {
    scenarios.push({ name: 'Combined Wellness Package', overrides: { smoker: false, bmi: 24.0, physical_activity_level: 'active' } });
  }

  setLoading(whatIfBtn, true);
  try {
    const res = await apiRequest('/api/v1/predict/what-if', {
      method: 'POST',
      body: JSON.stringify({ baseline, prompt: prompt || null, scenarios }),
    });
    const base = res.baseline;
    outEl.innerHTML = `
      <div class="list-item">
        <strong>Baseline Profile</strong>
        <span>Premium: <strong>$${Number(base.premium_estimate).toLocaleString()}</strong> | Risk: ${base.risk_score} (${escapeHtml(base.risk_tier)}) | Cohort: ${escapeHtml(base.cohort_name)}</span>
      </div>
      ${(res.scenarios || []).map(sc => `
        <div class="list-item">
          <strong>${escapeHtml(sc.name)}</strong>
          <span>Projected Premium: <strong>$${Number(sc.premium_estimate).toLocaleString()}</strong> (${sc.annual_savings >= 0 ? `Save $${sc.annual_savings.toLocaleString()}/yr` : `+$${Math.abs(sc.annual_savings).toLocaleString()}/yr`})</span>
          <span class="muted">Risk: ${sc.risk_score} (${escapeHtml(sc.risk_tier)}) | Cohort: ${escapeHtml(sc.cohort_name)}</span>
          <span class="muted">Changes: ${Object.entries(sc.applied_changes || {}).map(([k, v]) => `${k}: ${v.from} -> ${v.to}`).join(', ') || 'No change from baseline'}</span>
        </div>
      `).join('')}
    `;
  } catch (err) {
    errEl.textContent = err.message;
  } finally {
    setLoading(whatIfBtn, false);
    if (whatIfBtn.querySelector('.btn-text')) whatIfBtn.querySelector('.btn-text').textContent = 'Run What-If Simulation';
  }
});

// --- Reverse Optimization ---
const reverseOptBtn = document.getElementById('reverse-opt-btn');
if (reverseOptBtn) reverseOptBtn.dataset.defaultText = 'Optimize Controllable Factors';
reverseOptForm?.addEventListener('submit', async (e) => {
  e.preventDefault();
  const errEl = document.getElementById('reverse-opt-error');
  const outEl = document.getElementById('reverse-opt-results');
  errEl.textContent = '';

  const baseline = getBaselineProfile();
  const target_premium = Number(document.getElementById('target-premium').value);
  setLoading(reverseOptBtn, true);
  try {
    const res = await apiRequest('/api/v1/predict/reverse-optimize', {
      method: 'POST',
      body: JSON.stringify({ baseline, target_premium }),
    });
    outEl.innerHTML = `
      <div class="list-item">
        <strong>Baseline: $${Number(res.baseline_premium).toLocaleString()} &rarr; Target: $${Number(res.target_premium).toLocaleString()}</strong>
        <span class="muted">${res.achievable ? 'Target is achievable via controllable lifestyle/clinical improvements.' : 'Showing closest achievable reductions; structural factors (age, sex, region, chronic count) remain fixed.'}</span>
      </div>
      ${(res.plans || []).map(p => `
        <div class="list-item">
          <strong>${escapeHtml(p.plan_name)} — $${Number(p.projected_premium).toLocaleString()}</strong>
          <span>Annual Savings: <strong>$${Number(p.savings).toLocaleString()}</strong> | Risk: ${p.projected_risk_score} (${escapeHtml(p.projected_risk_tier)}) | ${p.target_achieved ? 'Target Met' : `Gap: $${p.gap_to_target}`}</span>
          <span class="muted">Actions: ${(p.actions || []).map(escapeHtml).join(' • ')}</span>
        </div>
      `).join('')}
    `;
  } catch (err) {
    errEl.textContent = err.message;
  } finally {
    setLoading(reverseOptBtn, false);
    if (reverseOptBtn.querySelector('.btn-text')) reverseOptBtn.querySelector('.btn-text').textContent = 'Optimize Controllable Factors';
  }
});

// --- Cohorts & Risk Pool ---
async function loadCohorts() {
  const grid = document.getElementById('cohorts-grid');
  if (!grid || !isAuthenticated()) return;
  try {
    const res = await apiRequest('/api/v1/predict/cohorts');
    const cohorts = res.cohorts || [];
    grid.innerHTML = cohorts.map(c => `
      <div class="cohort-card">
        <strong>${escapeHtml(c.cohort_name)}</strong>
        <span>Members: ${c.member_count} | Avg Age: ${c.avg_age}</span>
        <span>Avg Premium: <strong>$${Number(c.avg_premium).toLocaleString()}</strong></span>
        <span>Avg Risk: ${Number(c.avg_risk_score).toFixed(3)}</span>
        <span class="muted">BMI: ${c.avg_bmi} | SBP: ${c.avg_systolic_bp} | HbA1c: ${c.avg_hba1c}% | Smokers: ${Math.round(c.smoker_rate * 100)}%</span>
      </div>
    `).join('');
  } catch (err) {
    grid.innerHTML = `<div class="list-item"><span class="muted">${escapeHtml(err.message)}</span></div>`;
  }
}
document.getElementById('refresh-cohorts-btn')?.addEventListener('click', loadCohorts);

const poolSimBtn = document.getElementById('pool-sim-btn');
if (poolSimBtn) poolSimBtn.dataset.defaultText = 'Simulate Risk Pool';
poolSimForm?.addEventListener('submit', async (e) => {
  e.preventDefault();
  const errEl = document.getElementById('pool-sim-error');
  const outEl = document.getElementById('pool-sim-results');
  errEl.textContent = '';

  const payload = {
    pool_size: Number(document.getElementById('pool-size').value),
    smoker_rate: Number(document.getElementById('pool-smoker-rate').value),
    sedentary_rate: Number(document.getElementById('pool-sedentary-rate').value),
    wellness_adoption_rate: Number(document.getElementById('pool-adoption').value),
    expense_loading_pct: Number(document.getElementById('pool-loading').value),
  };

  setLoading(poolSimBtn, true);
  try {
    const res = await apiRequest('/api/v1/predict/cohort-pool', { method: 'POST', body: JSON.stringify(payload) });
    const base = res.baseline_pool;
    const post = res.post_intervention_pool;
    outEl.innerHTML = `
      <div class="result-kpi-grid" style="margin-bottom:14px;">
        <div class="kpi-box"><span class="stat-label">Baseline Avg Premium</span><strong>$${Number(base.avg_premium).toLocaleString()}</strong><small>Loss Ratio: ${(base.loss_ratio * 100).toFixed(1)}%</small></div>
        <div class="kpi-box"><span class="stat-label">Post-Wellness Avg Premium</span><strong>$${Number(post.avg_premium).toLocaleString()}</strong><small>High-Risk Reduced: ${res.high_risk_members_reduced} members</small></div>
        <div class="kpi-box"><span class="stat-label">Per-Member Savings</span><strong>$${Number(res.per_member_premium_savings).toLocaleString()}/yr</strong><small>at ${Math.round(res.wellness_adoption_rate * 100)}% adoption</small></div>
        <div class="kpi-box"><span class="stat-label">Total Pool Claims Saved</span><strong>$${Number(res.total_claims_savings).toLocaleString()}</strong><small>Pool Size: ${res.pool_size}</small></div>
      </div>
      <div class="two-col-grid">
        <div class="subpanel">
          <h4>Baseline Cohort Mix</h4>
          ${(base.cohort_distribution || []).map(d => `<div class="sens-point"><span>${escapeHtml(d.cohort_name)}</span><strong>${d.count} (${d.share_pct}%)</strong></div>`).join('')}
        </div>
        <div class="subpanel">
          <h4>Post-Intervention Cohort Mix</h4>
          ${(post.cohort_distribution || []).map(d => `<div class="sens-point"><span>${escapeHtml(d.cohort_name)}</span><strong>${d.count} (${d.share_pct}%)</strong></div>`).join('')}
        </div>
      </div>
    `;
  } catch (err) {
    errEl.textContent = err.message;
  } finally {
    setLoading(poolSimBtn, false);
    if (poolSimBtn.querySelector('.btn-text')) poolSimBtn.querySelector('.btn-text').textContent = 'Simulate Risk Pool';
  }
});

// --- Dashboard History ---
async function loadQuoteHistory() {
  const container = document.getElementById('dashboard-quote-history');
  if (!container || !isAuthenticated()) return;
  try {
    const data = await apiRequest('/api/v1/predict/history?limit=5');
    const items = data.items || [];
    if (items.length && !window.latestPremium) {
      window.latestPremium = items[0].premium_estimate;
      window.latestRisk = items[0].risk_score;
      window.latestRiskTier = items[0].risk_tier;
      window.latestPlanTier = items[0].recommended_plan_tier;
      updateSummaryCards();
    }
    if (!items.length) {
      container.innerHTML = '<div class="list-item"><span class="muted">No assessments yet. Run one in Quotes &amp; Assessment.</span></div>';
      return;
    }
    container.innerHTML = items.map(it => `
      <div class="list-item">
        <strong>$${Number(it.premium_estimate).toLocaleString()} — ${escapeHtml(it.risk_tier || 'Assessed')} Risk (${Number(it.risk_score).toFixed(3)})</strong>
        <span class="muted">Age ${it.age}, BMI ${it.bmi}, BP ${it.systolic_bp || 120}/${it.diastolic_bp || 80}, HbA1c ${it.hba1c || 5.4}% | ${escapeHtml(it.cohort_name || 'Cohort')}</span>
      </div>
    `).join('');
  } catch {}
}

// --- Claims ---
const claimSubmitBtn = document.getElementById('claim-submit-btn');
if (claimSubmitBtn) claimSubmitBtn.dataset.defaultText = 'Submit Claim';
claimForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const msgEl = document.getElementById('claim-message');
  msgEl.textContent = '';
  msgEl.className = 'message-box';
  const payload = {
    claim_type: document.getElementById('claim-type').value,
    amount: Number(document.getElementById('claim-amount').value),
    description: document.getElementById('claim-description').value || 'Claim submitted from UI',
    status: 'submitted',
  };
  setLoading(claimSubmitBtn, true);
  try {
    const res = await apiRequest('/api/v1/claims', { method: 'POST', body: JSON.stringify(payload) });
    msgEl.textContent = `Claim created — ID: ${res.id}, Status: ${res.status}`;
    msgEl.classList.add('success');
    claimForm.reset();
    await loadClaims(true);
    updateSummaryCards();
  } catch (err) {
    msgEl.textContent = err.message;
    msgEl.classList.add('error');
  } finally {
    setLoading(claimSubmitBtn, false);
    if (claimSubmitBtn.querySelector('.btn-text')) claimSubmitBtn.querySelector('.btn-text').textContent = 'Submit Claim';
  }
});

async function loadClaims(render = true) {
  if (!isAuthenticated()) return;
  try {
    const data = await apiRequest('/api/v1/claims?limit=10');
    const items = data.items || [];
    window.claimCount = items.length;
    window.approvedCount = items.filter(i => i.status === 'approved').length;
    if (render) renderClaims(items, document.getElementById('claims-list'));
    updateSummaryCards();
  } catch {
    window.claimCount = 0;
    updateSummaryCards();
  }
}

function updateSummaryCards() {
  if (summary.premium) summary.premium.textContent = `$${Number(window.latestPremium || 0).toFixed(2)}`;
  if (summary.risk) summary.risk.textContent = Number(window.latestRisk || 0).toFixed(2);
  if (summary.riskTier) summary.riskTier.textContent = window.latestRiskTier ? `tier: ${window.latestRiskTier}` : 'current profile';
  if (summary.planTier) summary.planTier.textContent = window.latestPlanTier || 'risk-adjusted estimate';
  if (summary.claims) summary.claims.textContent = String(window.claimCount || 0);
  const total = window.claimCount || 0;
  const rate = total ? Math.round(((window.approvedCount || 0) / total) * 100) : 0;
  if (summary.approval) summary.approval.textContent = `${rate}%`;
}

function renderClaims(items, container) {
  if (!container) return;
  if (!items.length) { container.innerHTML = '<div class="list-item"><span class="muted">No claims yet. Submit your first claim above.</span></div>'; return; }
  container.innerHTML = items.map(item => `
    <div class="list-item">
      <strong>${escapeHtml(item.claim_type)}</strong>
      <span class="muted">${escapeHtml(item.description)}</span>
      <span>Amount: $${Number(item.amount).toFixed(2)} — ID: ${escapeHtml(item.id || item._id || '-')}</span>
      <span class="badge ${escapeHtml(item.status)}">${escapeHtml(item.status)}</span>
    </div>
  `).join('');
}

async function loadAdminClaims() {
  if (!isAdmin()) {
    document.getElementById('admin-claims-list').innerHTML = '<div class="list-item"><span class="muted">Admin access required.</span></div>';
    return;
  }
  try {
    const data = await apiRequest('/api/v1/admin/claims?limit=20');
    const items = data.items || [];
    document.getElementById('admin-total').textContent = String(items.length);
    document.getElementById('admin-pending').textContent = String(items.filter(i => i.status === 'submitted' || i.status === 'pending').length);
    document.getElementById('admin-approved').textContent = String(items.filter(i => i.status === 'approved').length);
    const rate = items.length ? Math.round((items.filter(i => i.status === 'approved').length / items.length) * 100) : 0;
    document.getElementById('admin-rate').textContent = `${rate}%`;
    renderAdminClaims(items);
  } catch (err) {
    document.getElementById('admin-claims-list').innerHTML = `<div class="list-item"><span class="muted">${escapeHtml(err.message)}</span></div>`;
  }
}

function renderAdminClaims(items) {
  const container = document.getElementById('admin-claims-list');
  if (!items.length) { container.innerHTML = '<div class="list-item"><span class="muted">No claims to review.</span></div>'; return; }
  container.innerHTML = items.map(item => `
    <div class="list-item">
      <strong>${escapeHtml(item.claim_type)}</strong>
      <span class="muted">User: ${escapeHtml(item.user_id)}</span>
      <span>Amount: $${Number(item.amount).toFixed(2)} — ID: ${escapeHtml(item.id || item._id || '-')}</span>
      <span class="badge ${escapeHtml(item.status)}">${escapeHtml(item.status)}</span>
      <div class="admin-actions">
        <button class="secondary-btn" data-approve="${escapeHtml(item.id || item._id)}" type="button">Approve</button>
        <button class="secondary-btn" data-reject="${escapeHtml(item.id || item._id)}" type="button">Reject</button>
      </div>
    </div>
  `).join('');
  container.querySelectorAll('[data-approve]').forEach(btn => btn.addEventListener('click', async () => {
    await updateClaimStatus(btn.dataset.approve, 'approved');
  }));
  container.querySelectorAll('[data-reject]').forEach(btn => btn.addEventListener('click', async () => {
    await updateClaimStatus(btn.dataset.reject, 'rejected');
  }));
}

async function updateClaimStatus(claimId, status) {
  try {
    await apiRequest(`/api/v1/claims/${claimId}/status`, { method: 'PATCH', body: JSON.stringify({ status, reviewer: state.user?.name || 'Admin' }) });
    await loadAdminClaims();
    await loadClaims(false);
    updateSummaryCards();
  } catch (err) {
    alert(err.message);
  }
}
document.getElementById('load-admin-claims')?.addEventListener('click', loadAdminClaims);

renderRoute();
updateSummaryCards();
