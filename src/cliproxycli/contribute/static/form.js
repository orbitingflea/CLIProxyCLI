'use strict';
const main = document.querySelector('main');
const nonce = main.dataset.nonce;
const prefix = main.dataset.prefix || '';
const message = document.querySelector('#message');
const start = document.querySelector('#start');
const form = document.querySelector('#submit');
const code = document.querySelector('#code');
const again = document.querySelector('#again');
again.addEventListener('click', () => window.location.reload());
async function post(path, data) {
  return fetch('/add-account/' + path, {
    method: 'POST', credentials: 'same-origin', cache: 'no-store',
    headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
  });
}
start.addEventListener('click', async () => {
  start.disabled = true;
  message.textContent = 'Preparing link…';
  try {
    const response = await post(prefix + 'start', {nonce});
    if (!response.ok) throw new Error();
    const data = await response.json();
    document.querySelector('#authorize').href = data.url;
    document.querySelector('#login').hidden = false;
    form.hidden = false;
    message.textContent = '';
  } catch {
    message.textContent = 'Could not get link. Start again.';
    again.hidden = false;
  }
});
form.addEventListener('submit', async event => {
  event.preventDefault();
  const value = code.value.trim();
  code.value = '';
  form.querySelector('button').disabled = true;
  message.textContent = 'Adding account…';
  try {
    const response = await post(prefix + 'submit', {nonce, code: value});
    if (!response.ok) throw new Error();
    const result = await response.json();
    form.hidden = true;
    document.querySelector('#login').hidden = true;
    document.querySelector('#authorize').removeAttribute('href');
    if (result.result === 'added') {
      message.textContent = 'Added: ' + result.email;
    } else if (result.result === 'logged in again') {
      message.textContent = 'Logged in again: ' + result.email + '. The new login replaced the old one.';
    } else {
      message.textContent = result.reason;
      again.hidden = false;
    }
  } catch {
    message.textContent = 'Request rejected. Start again.';
    again.hidden = false;
  }
});
