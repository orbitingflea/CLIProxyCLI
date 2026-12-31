'use strict';
const nonce = document.querySelector('main').dataset.nonce;
const message = document.querySelector('#message');
const browserStart = document.querySelector('#browser-start');
const start = document.querySelector('#start');
const browserLogin = document.querySelector('#browser-login');
const browserAuthorize = document.querySelector('#browser-authorize');
const browserForm = document.querySelector('#browser-submit');
const callback = document.querySelector('#callback');
const login = document.querySelector('#login');
const authorize = document.querySelector('#authorize');
const code = document.querySelector('#code');
const copy = document.querySelector('#copy');
const again = document.querySelector('#again');
again.addEventListener('click', () => window.location.reload());
copy.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(code.textContent);
    copy.textContent = 'Copied';
    setTimeout(() => { copy.textContent = 'Copy code'; }, 1500);
  } catch {
    copy.textContent = 'Copy failed';
  }
});
function setStartDisabled(disabled) {
  browserStart.disabled = disabled;
  start.disabled = disabled;
}
async function post(path, data) {
  return fetch('/add-account/' + path, {
    method: 'POST', credentials: 'same-origin', cache: 'no-store',
    headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
  });
}
function finish(text, showAgain) {
  login.hidden = true;
  authorize.removeAttribute('href');
  code.textContent = '';
  browserLogin.hidden = true;
  browserAuthorize.removeAttribute('href');
  callback.value = '';
  message.textContent = text;
  again.hidden = !showAgain;
}
function showResult(data) {
  if (data.result === 'added') {
    finish('Added: ' + data.email, false);
  } else if (data.result === 'logged in again') {
    finish('Logged in again: ' + data.email + '. The new login replaced the old one.', false);
  } else {
    finish(data.reason || 'Login failed. Start again.', true);
  }
}
async function poll() {
  try {
    const response = await post('codex/poll', {nonce});
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (data.status === 'pending') {
      setTimeout(poll, 2000);
      return;
    }
    showResult(data);
  } catch {
    finish('Request rejected. Start again.', true);
  }
}
start.addEventListener('click', async () => {
  setStartDisabled(true);
  message.textContent = 'Preparing device code…';
  try {
    const response = await post('codex/start', {nonce});
    if (!response.ok) throw new Error();
    const data = await response.json();
    authorize.href = data.url;
    code.textContent = data.code;
    login.hidden = false;
    message.textContent = 'Waiting for login to finish…';
    setTimeout(poll, 2000);
  } catch {
    finish('Could not get device code. Start again.', true);
  }
});
browserStart.addEventListener('click', async () => {
  setStartDisabled(true);
  message.textContent = 'Preparing link…';
  try {
    const response = await post('codex/browser/start', {nonce});
    if (response.status === 409) {
      message.textContent = 'Another browser login is in progress. Try again in a moment, or use device code.';
      setStartDisabled(false);
      return;
    }
    if (!response.ok) throw new Error();
    const data = await response.json();
    browserAuthorize.href = data.url;
    browserLogin.hidden = false;
    message.textContent = '';
  } catch {
    finish('Could not get link. Start again.', true);
  }
});
browserForm.addEventListener('submit', async event => {
  event.preventDefault();
  const value = callback.value.trim();
  callback.value = '';
  browserForm.querySelector('button').disabled = true;
  message.textContent = 'Adding account…';
  try {
    const response = await post('codex/browser/submit', {nonce, callback: value});
    if (!response.ok) throw new Error();
    showResult(await response.json());
  } catch {
    finish('Request rejected. Start again.', true);
  }
});
