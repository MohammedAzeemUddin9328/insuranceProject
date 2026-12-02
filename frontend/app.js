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
  claims: document.getElementById('summary-claims'),
  approval: document.getElementById('summary-approval'),
};

// Forms
const quoteForm = document.getElementById('quote-form');
const claimForm = document.getElementById('claim-form');

const state = {
  token: localStorage.getItem('health_ai_token') || '',
  user: JSON.parse(localStorage.getItem('health_ai_user') || 'null'),
};

// --- Helpers ---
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
const protectedRoutes = ['/dashboard', '/quotes', '/claims', '/admin'];
const publicRoutes = ['/login', '/register'];

function navigate(path, replace = false) {
  if (replace) history.replaceState({}, '', path);
  else history.pushState({}, '', path);
  renderRoute();
}

function renderRoute() {
  const path = window.location.pathname;
  const authed = isAuthenticated();

  // Default route /
  if (path === '/' || path === '/index.html') {
    if (authed) { navigate('/dashboard', true); return; }
    else { navigate('/login', true); return; }
  }

  // Auth guard: block protected if not authed
  if (protectedRoutes.includes(path) && !authed) {
    navigate('/login', true);
    return;
  }
  // If authed and trying to visit login/register, redirect to dashboard
  if (publicRoutes.includes(path) && authed) {
    navigate('/dashboard', true);
    return;
  }
  // Admin guard
  if (path === '/admin' && authed && !isAdmin()) {
    navigate('/dashboard', true);
    return;
  }

  // Show correct view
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
    const pageMap = { '/dashboard': 'page-dashboard', '/quotes': 'page-quotes', '/claims': 'page-claims', '/admin': 'page-admin' };
    const pageId = pageMap[path] || 'page-dashboard';
    const el = document.getElementById(pageId);
    if (el) el.classList.remove('hidden');

    // Nav active
    document.querySelectorAll('.nav-item').forEach(a => {
      const route = a.dataset.route;
      const expected = path.replace('/', '') || 'dashboard';
      a.classList.toggle('active', route === expected);
    });

    // Update auth UI
    userChip.textContent = authed ? `${state.user.name} (${state.user.role})` : 'Not signed in';
    navAdmin.classList.toggle('hidden', !isAdmin());

    // Load data for page
    if (path === '/dashboard') { updateSummaryCards(); loadClaims(false); }
    if (path === '/claims') loadClaims(true);
    if (path === '/admin') loadAdminClaims();
    document.title = `Health Insurance AI — ${path.replace('/', '').replace(/^\w/, c => c.toUpperCase())}`;
  }
}

// Intercept link clicks
document.addEventListener('click', (e) => {
  const link = e.target.closest('a[data-link]');
  if (link) {
    e.preventDefault();
    navigate(link.getAttribute('href'));
  }
});
window.addEventListener('popstate', renderRoute);

// --- Validation ---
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
  ['reg-name-error','reg-email-error','reg-password-error','reg-confirm-error'].forEach(id => showFieldError(id,''));

  const name = document.getElementById('reg-name').value.trim();
  const email = document.getElementById('reg-email').value.trim();
  const password = document.getElementById('reg-password').value;
  const confirm = document.getElementById('reg-confirm').value;
  const role = document.getElementById('reg-role').value;
  let valid = true;
  if (!name || name.length < 2) { showFieldError('reg-name-error','Full name required (min 2 chars).'); valid=false; }
  if (!email || !validateEmail(email)) { showFieldError('reg-email-error','Enter a valid email.'); valid=false; }
  if (!password || password.length < 8) { showFieldError('reg-password-error','Password must be at least 8 characters.'); valid=false; }
  if (password !== confirm) { showFieldError('reg-confirm-error','Passwords do not match.'); valid=false; }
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

// --- Logout (prevent back-button bypass) ---
logoutBtn.addEventListener('click', async () => {
  try { await apiRequest('/api/v1/auth/logout', { method: 'POST' }); } catch {}
  clearSession();
  // Clear history state and force login
  history.replaceState(null, '', '/login');
  renderRoute();
  // Extra: push login again to block back
  history.pushState(null, '', '/login');
  window.addEventListener('popstate', function blockBack() {
    if (!isAuthenticated()) { history.replaceState(null, '', '/login'); renderRoute(); }
  }, { once: true });
});

// --- Quotes ---
const quoteBtn = document.getElementById('quote-btn');
const quoteResult = document.getElementById('quote-result');
const quoteError = document.getElementById('quote-error');
if (quoteBtn) quoteBtn.dataset.defaultText = 'Generate Quote';
quoteForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  quoteError.textContent = '';
  const quote = {
    age: Number(document.getElementById('age').value),
    sex: document.getElementById('sex').value,
    bmi: Number(document.getElementById('bmi').value),
    children: Number(document.getElementById('children').value),
    smoker: document.getElementById('smoker').value === 'true',
    region: document.getElementById('region').value,
  };
  setLoading(quoteBtn, true);
  try {
    const res = await apiRequest('/api/v1/predict/quote', { method: 'POST', body: JSON.stringify(quote) });
    window.latestPremium = res.premium_estimate;
    window.latestRisk = res.risk_score;
    document.getElementById('premium-result').textContent = `$${res.premium_estimate}`;
    document.getElementById('risk-result').textContent = res.risk_score;
    document.getElementById('explanation-result').textContent = res.explanation;
    quoteResult.classList.remove('hidden');
    updateSummaryCards();
  } catch (err) {
    quoteError.textContent = err.message;
  } finally {
    setLoading(quoteBtn, false);
    if (quoteBtn.querySelector('.btn-text')) quoteBtn.querySelector('.btn-text').textContent = 'Generate Quote';
  }
});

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
  if (summary.claims) summary.claims.textContent = String(window.claimCount || 0);
  const total = window.claimCount || 0;
  const rate = total ? Math.round(((window.approvedCount||0)/total)*100) : 0;
  if (summary.approval) summary.approval.textContent = `${rate}%`;
}
function renderClaims(items, container) {
  if (!container) return;
  if (!items.length) { container.innerHTML = '<div class="list-item"><span class="muted">No claims yet. Submit your first claim above.</span></div>'; return; }
  container.innerHTML = items.map(item => `
    <div class="list-item">
      <strong>${item.claim_type}</strong>
      <span class="muted">${item.description}</span>
      <span>Amount: $${Number(item.amount).toFixed(2)} — ID: ${item.id || item._id || '-'}</span>
      <span class="badge ${item.status}">${item.status}</span>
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
    // Stats
    document.getElementById('admin-total').textContent = String(items.length);
    document.getElementById('admin-pending').textContent = String(items.filter(i=>i.status==='submitted'||i.status==='pending').length);
    document.getElementById('admin-approved').textContent = String(items.filter(i=>i.status==='approved').length);
    const rate = items.length ? Math.round((items.filter(i=>i.status==='approved').length/items.length)*100) : 0;
    document.getElementById('admin-rate').textContent = `${rate}%`;
    renderAdminClaims(items);
  } catch (err) {
    document.getElementById('admin-claims-list').innerHTML = `<div class="list-item"><span class="muted">${err.message}</span></div>`;
  }
}
function renderAdminClaims(items) {
  const container = document.getElementById('admin-claims-list');
  if (!items.length) { container.innerHTML = '<div class="list-item"><span class="muted">No claims to review.</span></div>'; return; }
  container.innerHTML = items.map(item => `
    <div class="list-item">
      <strong>${item.claim_type}</strong>
      <span class="muted">User: ${item.user_id}</span>
      <span>Amount: $${Number(item.amount).toFixed(2)} — ID: ${item.id || item._id || '-'}</span>
      <span class="badge ${item.status}">${item.status}</span>
      <div class="admin-actions">
        <button class="secondary-btn" data-approve="${item.id || item._id}" type="button">Approve</button>
        <button class="secondary-btn" data-reject="${item.id || item._id}" type="button">Reject</button>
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

// Initial route
renderRoute();
updateSummaryCards();
