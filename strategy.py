"""Стратегия торговли на основе количественных новостей.

Правила и параметры подобраны по 48 обучающим торговым дням. Бот
оценивает отклонение факта от прогноза с учётом смысла показателя
и того, относится ли он к самой компании или её конкурентам.
При сильном положительном сигнале и достаточной ожидаемой чистой
доходности бот покупает акции, иначе ждёт. Позиция обычно закрывается
через 20 секунд после новости либо раньше при отрицательном сигнале.

Пример: train-01, шаг 1935, S02. Доля отменённых заказов своей сети
составила 24% при прогнозе 43%. Положительный сюрприз — 19 п.п.;
через 30 секунд средняя котировка выросла примерно на 119 б.п.
Это изменение котировки, а не гарантированная доходность сделки.

Бот учитывает спред, комиссию 0,05% на каждой стороне, задержку
исполнения не менее секунды и доступную глубину стакана. Использует
IOC-заявки с ограничением цены и объёма, дополнительный запас 20 б.п.
на ошибку прогноза и резервирование средств под заявки в пути.
При временно пустом стакане ожидает восстановления котировок до двух
секунд, не продлевая торговое окно. Историческая проверка приближённая:
она не моделирует полностью влияние собственных заявок на рынок.
"""
import re

POS = ('продлен', 'повторн', 'без доработ', 'оплат в срок')
NEG = ('отменен', 'расторгнут', 'с доработ', 'просроченн')
SCOPES = ('ниже — цифры наших точек', 'взяли данные своих площадок',
          'смотрим на свою сеть', 'ниже — цифры соседней сети',
          'взяли данные конкурентов', 'смотрим на конкурирующую сеть')
NUM = re.compile(r'(\d+)\s*%')
THRESHOLD = 6
ENTRY_WINDOW = 8
HOLD = 20
BUFFER = 15
EDGE_RESERVE = 20  # additional forecast uncertainty reserve, in basis points


def _score(text):
    t = text.lower().replace('ё', 'е').split('\n')[0]
    vals = list(NUM.finditer(t))
    if len(vals) != 2:
        return 0
    scope = 0
    for i, phrase in enumerate(SCOPES):
        if phrase in t:
            scope = 1 if i < 3 else -1
    metric = 0
    tail = t[max(0, vals[0].start() - 90):]
    for i, phrase in enumerate(POS + NEG):
        if phrase in tail:
            metric = 1 if i < 4 else -1
    first, second = int(vals[0][1]), int(vals[1][1])
    prefix = t[max(0, vals[0].start() - 25):vals[0].start()]
    delta = second - first if any(s in prefix for s in ('ждали', 'прогнозу', 'план заложили')) else first - second
    return delta * scope * metric


def init(meta):
    symbols = sorted(meta['instruments'])
    n = len(symbols)
    return {'symbols': symbols,
            'ticks': [int(meta['instruments'][s]['tick_size_kopecks']) for s in symbols],
            'sectors': [meta['instruments'][s]['sector'] for s in symbols],
            'liquidity': [{'L':0,'M':1,'H':2}.get(meta['instruments'][s].get('liquidity'),1) for s in symbols],
            'kind': [0]*n,
            'duration': int(meta['duration_s']), 'fee': int(meta['fee_bps']),
            'max_position': int(meta['max_position']), 'max_order': int(meta.get('max_order', 10)),
            'until': [0]*n, 'exit': [0]*n, 'ref2': [0]*n, 'strength': [0]*n, 'recover_until': [-1]*n}


def _fee(value, bps):
    return (value*bps+9999)//10000


def act(obs, state):
    noop = {'type':'NOOP'}
    t = int(obs['step']); portfolio = obs['portfolio']; news = obs['news']
    pos = portfolio['positions']; until = state['until']
    # Exact idle fast path: without news, positions or an open entry window,
    # the policy cannot place a trade or change its memory.
    if not news and t >= max(until, default=0) and not any(pos.values()):
        return noop, state
    end = state['duration']; symbols = state['symbols']; ticks = state['ticks']; fee = state['fee']
    books = obs['books']; n = len(symbols); recover = state['recover_until']
    # No persistent order queues; exchange state is the source of truth.
    # Prices from books are in ticks, calculations below in kopecks.
    bids = [0]*n; asks = [0]*n
    for i, s in enumerate(symbols):
        # Outside news updates, only held positions, live entries and recovery
        # deadlines can use quotes. Other instruments have no effect on a decision.
        if not news and not pos[s] and t >= until[i] and recover[i] < 0:
            continue
        book = books[s]
        if book['bids']:
            bids[i] = int(book['bids'][0][0])*ticks[i]
        if book['asks']:
            asks[i] = int(book['asks'][0][0])*ticks[i]
    for item in news:
        score = _score(item['text'])
        direct = item['mentioned_symbols']; sectors = item['mentioned_sectors']
        for i, s in enumerate(symbols):
            if not (s in direct if direct else state['sectors'][i] in sectors if sectors else True):
                continue
            if score <= -THRESHOLD:
                state['exit'][i] = t; state['until'][i] = 0; state['strength'][i] = 0
                state['recover_until'][i] = -1
            if score >= THRESHOLD and (direct or sectors):
                # Preserve an existing position's reference when quotes disappear.
                valid = bids[i] > 0 and asks[i] > 0
                if not valid and (portfolio['positions'][s] > 0 or
                                  portfolio['pending_buys'][s] > 0 or
                                  t < state['until'][i]):
                    continue
                state['recover_until'][i] = -1 if valid else t+2
                state['exit'][i] = min(t+HOLD, end-5)
                state['until'][i] = min(t+ENTRY_WINDOW, end-10)
                state['ref2'][i] = bids[i]+asks[i] if valid else 0; state['strength'][i] = score
                state['kind'][i] = (1 if s == direct[0] else 4) if direct else 2
    # First valid quote after a short observation gap. Original timestamps
    # are kept; a missing book must not extend the trading window.
    for i in range(n):
        deadline = state['recover_until'][i]
        if deadline < 0:
            continue
        if t > deadline:
            state['until'][i] = 0
            state['strength'][i] = 0
            state['recover_until'][i] = -1
        elif bids[i] > 0 and asks[i] > 0:
            state['ref2'][i] = bids[i]+asks[i]
            state['recover_until'][i] = -1
    if t+1 >= end:
        return noop, state
    freepos = portfolio['free_positions']; cash = int(portfolio['free_cash_kopecks'])
    # Commands in transit are not reserved by the exchange. Conservatively
    # reserve the full limit cost, including fee rounded up for each lot.
    pending_buy = dict.fromkeys(symbols, 0)
    pending_sell = dict.fromkeys(symbols, 0)
    for item in obs['pending']:
        cmd = item['command']
        if cmd['type'] == 'NOOP':
            continue
        if cmd['type'] != 'PLACE' or cmd.get('tif') != 'IOC':
            return noop, state
        s = cmd['symbol']; qty = int(cmd['qty_lots'])
        if cmd['side'] == 'BUY':
            p = int(cmd['price_ticks'])*ticks[symbols.index(s)]
            cash -= qty*(p+_fee(p,fee))
            pending_buy[s] += qty
        else:
            pending_sell[s] += qty
    max_order = state['max_order']; max_pos = state['max_position']
    # Liquidate expired positions first. Never sell more than is free.
    i = -1; best = -1
    for j,s in enumerate(symbols):
        if pos[s] > 0 and freepos[s] > pending_sell[s] and bids[j] > 0 and (t >= state['exit'][j] or t >= end-25):
            value = pos[s]*bids[j]
            if value > best:
                i,best = j,value
    if i >= 0:
        s = symbols[i]; tick = ticks[i]; p = bids[i]
        offset = (p*BUFFER+10000*tick-1)//(10000*tick)
        lim = max(1, p//tick-offset)
        available = sum(int(q) for p,q in books[s]['bids'][:5] if p >= lim)
        qty = min(max_order,int(freepos[s])-pending_sell[s],available)
        if qty > 0:
            return {'type':'PLACE','symbol':s,'side':'SELL','qty_lots':qty,'price_ticks':lim,'tif':'IOC'},state
    if t >= end-40 or cash <= 0:
        return noop,state
    i = -1; best = -1e100; qty_best = 0; lim_best = 0
    for j,s in enumerate(symbols):
        a,b,ref2 = asks[j],bids[j],state['ref2'][j]
        if t >= state['until'][j] or a <= 0 or b <= 0 or ref2 <= 0 or pos[s] >= max_pos or pending_sell[s] > 0 or cash*1000 <= a*1001:
            continue
        change = (2*a-ref2)*10000/ref2
        spread = (a-b)*20000/ref2
        if change >= 60 or spread >= 18:
            continue
        tick = ticks[j]; offset = (a*(30 if t < state['until'][j]-ENTRY_WINDOW+5 else 20)+10000*tick-1)//(10000*tick)
        kind = state['kind'][j]
        prediction = (80 if kind == 1 else 60 if kind == 2 else 20) + 1.7*(state['strength'][j]-12) + 9*(state['liquidity'][j]-1)
        edge = prediction - change - .5*spread - 2*fee - EDGE_RESERVE
        # Limit the worst admissible entry to the expected value net of fees.
        if edge <= 0:
            continue
        lim = min(a//tick+offset, int((ref2/2)*(1+(prediction-2*fee-.5*spread-EDGE_RESERVE)/10000)/tick))
        if lim < a//tick:
            continue
        p = lim*tick
        room = max_pos-int(pos[s])-max(int(portfolio['pending_buys'][s]),pending_buy[s])
        available = sum(int(q) for px,q in books[s]['asks'][:5] if px <= lim)
        qty = min(max_order,room,cash//(p+_fee(p,fee))) if available > 0 else 0
        if qty <= 0:
            continue
        # Relative expected opportunity in basis points, multiplied by available notional.
        score = edge*qty*a
        if score > best:
            i,best,qty_best,lim_best = j,score,qty,lim
    if i >= 0:
        return {'type':'PLACE','symbol':symbols[i],'side':'BUY','qty_lots':qty_best,'price_ticks':lim_best,'tif':'IOC'},state
    return noop,state
