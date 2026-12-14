/**
 * FruitLife AI client-side utilities:
 * - Dashboard count-up animation (respects prefers-reduced-motion)
 * - Floating Ask Me assistant widget (suggested chips, typing indicator, clear chat)
 * - Browser Notification helper
 */

(function () {
    const prefersReducedMotion =
        window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    function getCsrfToken() {
        const meta = document.querySelector('meta[name="csrf-token"]');
        if (meta && meta.content) return meta.content;
        const input = document.querySelector('input[name="csrfmiddlewaretoken"]');
        return input ? input.value : '';
    }

    // 1. Dashboard Count-Up Numbers (0.45s smooth step)
    document.querySelectorAll('[data-countup]').forEach(function (el) {
        const target = parseInt(el.dataset.countup, 10);
        if (isNaN(target) || target <= 0 || prefersReducedMotion) {
            return;
        }
        const duration = 450;
        const start = performance.now();
        el.textContent = '0';
        function tick(now) {
            const progress = Math.min(1, (now - start) / duration);
            el.textContent = String(Math.round(target * progress));
            if (progress < 1) {
                requestAnimationFrame(tick);
            }
        }
        requestAnimationFrame(tick);
    });

    // 2. Floating Ask Me Assistant
    const fab = document.getElementById('askMeFab');
    const panel = document.getElementById('askMePanel');
    const closeBtn = document.getElementById('askMeClose');
    const clearBtn = document.getElementById('askMeClear');
    const messagesBox = document.getElementById('askMeMessages');
    const form = document.getElementById('askMeForm');
    const input = document.getElementById('askMeInput');

    if (fab && panel && messagesBox && form && input) {
        const STORAGE_KEY = 'fruitlife_askme_history_v1';
        const endpoint = panel.dataset.endpoint;
        const scanId = panel.dataset.scanId || '';

        function loadHistory() {
            try {
                return JSON.parse(sessionStorage.getItem(STORAGE_KEY) || '[]');
            } catch (e) {
                return [];
            }
        }

        function saveHistory(items) {
            try {
                sessionStorage.setItem(STORAGE_KEY, JSON.stringify(items.slice(-30)));
            } catch (e) {
                // Ignore quota errors
            }
        }

        function appendBubble(role, text) {
            const div = document.createElement('div');
            div.className = 'askme-bubble ' + role;
            div.textContent = text;
            messagesBox.appendChild(div);
            messagesBox.scrollTop = messagesBox.scrollHeight;
        }

        function showTypingIndicator() {
            const el = document.createElement('div');
            el.className = 'askme-typing';
            el.id = 'askMeTyping';
            el.innerHTML = '<span></span><span></span><span></span>';
            messagesBox.appendChild(el);
            messagesBox.scrollTop = messagesBox.scrollHeight;
        }

        function hideTypingIndicator() {
            const el = document.getElementById('askMeTyping');
            if (el) el.remove();
        }

        function renderInitialHistory() {
            messagesBox.innerHTML = '';
            const items = loadHistory();
            if (items.length === 0) {
                appendBubble(
                    'bot',
                    'Hi! Ask me about ripeness stages, fruit storage, nutrition reference values, shelf-life estimates, your scan, or your inventory.'
                );
                return;
            }
            items.forEach(item => appendBubble(item.role, item.text));
        }

        async function sendMessage(message) {
            const clean = message.trim();
            if (!clean) return;

            input.value = '';
            appendBubble('user', clean);

            const history = loadHistory();
            history.push({ role: 'user', text: clean });
            saveHistory(history);

            showTypingIndicator();

            try {
                const resp = await fetch(endpoint, {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                        'X-CSRFToken': getCsrfToken(),
                    },
                    body: JSON.stringify({
                        message: clean,
                        scan_id: scanId || null,
                    }),
                });
                const data = await resp.json();
                hideTypingIndicator();
                const reply = data.reply || 'Unable to generate a response right now.';
                appendBubble('bot', reply);
                const updated = loadHistory();
                updated.push({ role: 'bot', text: reply });
                saveHistory(updated);
            } catch (err) {
                hideTypingIndicator();
                appendBubble('bot', 'Connection error while contacting the assistant.');
            }
        }

        fab.addEventListener('click', function () {
            panel.classList.toggle('open');
            if (panel.classList.contains('open')) {
                renderInitialHistory();
                input.focus();
            }
        });

        if (closeBtn) {
            closeBtn.addEventListener('click', function () {
                panel.classList.remove('open');
            });
        }

        if (clearBtn) {
            clearBtn.addEventListener('click', function () {
                sessionStorage.removeItem(STORAGE_KEY);
                renderInitialHistory();
            });
        }

        document.querySelectorAll('.askme-chip').forEach(function (chip) {
            chip.addEventListener('click', function () {
                sendMessage(chip.dataset.question || chip.textContent);
            });
        });

        form.addEventListener('submit', function (event) {
            event.preventDefault();
            sendMessage(input.value);
        });
    }

    // 3. Optional Browser Notification helper
    window.FruitLifeNotifications = {
        requestPermissionAndNotify: async function (alerts) {
            if (!('Notification' in window)) {
                return { supported: false, message: 'Browser notifications are not supported in this browser.' };
            }
            let permission = Notification.permission;
            if (permission === 'default') {
                permission = await Notification.requestPermission();
            }
            if (permission !== 'granted') {
                return { supported: true, granted: false, message: 'Notification permission was not granted.' };
            }
            if (Array.isArray(alerts) && alerts.length > 0) {
                const first = alerts[0];
                new Notification('FruitLife AI: ' + first.title, {
                    body: first.message,
                });
            }
            return { supported: true, granted: true, message: 'Browser notifications enabled.' };
        },
    };
})();
