# بهتر کردن ربات شطرنج — دو تغییر اصلی

## مشکل چی بود؟ (از ۸ راند آموزش)

1. **سیگنال آموزش ضعیف بود:** هر پوزیشن فقط با نتیجه‌ی آخر بازی برچسب می‌خورد (برد = ۱، باخت = ۰). یعنی اشتباه‌های وسط بازی هم برچسب «برد» می‌گرفتن. برای همین دقت اعتبارسنجی ۸ راند روی ۶۶ تا ۶۹٪ گیر کرده بود، با اینکه داده دو برابر و شبکه دو برابر شد.
2. **جستجو ساده بود:** مینی‌مکس با عمق ثابت، فقط یه ارزیابی شبکه رو تو هر برگ قبول می‌کنه.

## تغییر ۱ — برچسب با امتیاز استاک‌فیش (مهم‌تر)

حالا هر پوزیشن با **امتیاز خود استاک‌فیش برای همون پوزیشن** برچسب می‌خوره (تبدیل به احتمال برد). اشتباه همون لحظه برچسب بد می‌گیره. برچسب‌زنی مجانیه — امتیازها از همون حرکت‌هایی می‌آن که استاک‌فیش موقع بازی انتخاب کرده بود.

## تغییر ۲ — جستجوی MCTS

یه فایل جدید `mcts.py`: جستجوی مونت‌کارلو با شبکه‌ی ارزش. به‌جای عمق ثابت، وقتش رو می‌ذاره روی حرکت‌های امیدوارکننده و عمیق‌تر می‌ره. برای بازی کردن (نه آموزش).

## چه فایل‌هایی رو کپی کن

به پوشه‌ی `F:\py\teknosharif\ML-Lesson\Chess\chess_bot_project` کپی کن:

- `mcts.py` — جدید
- `generate_data.py` — جایگزین
- `train_loop.py` — جایگزین
- `chess_bot_nn.py` — جایگزین
- `test_improved.py` — جدید (اختیاری، برای تست)

**کپی نکن:** `value_net.py` اینجا نیست — فایل خودت همین الان شبکه‌ی بزرگ (۲۵۶→۱۲۸)ـه، دستش نزن.

## دستور آموزش با برچسب استاک‌فیش

```
python train_loop.py --rounds 5 --games 200 --engine stockfish --movetime 100 --label stockfish --match-games 50 --stockfish-path "F:\py\teknosharif\ML-Lesson\Chess\chess_bot_project\stockfish\stockfish-windows-x86-64-universal.exe"
```

چیزی که اتفاق می‌افته:

- داده‌ها می‌رن تو فایل **جدید** `value_data_eval.npz` (با داده‌های قدیمی قاطی نمی‌شن).
- شبکه از `value_net.pt` فعلی (r4 بزرگ) شروع می‌کنه — یعنی fine-tune، نه از صفر.
- مدل‌های جدید از **r5** به بعد شماره می‌خورن (r0 تا r4 already هستن).
- مسابقه‌ها ۵۰ بازی‌ان (به‌جای ۲۰) تا نویز کمتر بشه.
- زمان تقریباً مثل قبل: حدود ۱٫۵ تا ۲٫۵ ساعت برای ۵ راند.
- دقت اعتبارسنجی حالا یعنی «توافق با استاک‌فیش» — عددش مستقیم با ۶۶ تا ۶۹٪ قبلی قابل‌مقایسه نیست؛ تست واقعی امتیاز مسابقه و بازی روی تخته‌ست.
- حدود ۱۰٪ پوزیشن‌ها هنوز برچسب نتیجه‌ی بازی می‌گیرن (اونجاهایی که حرکت تصادفی بازی شد) — طبیعیه.

## تست MCTS

اول تست سریع (فقط python-chess می‌خواد، بدون torch):

```
python test_improved.py
```

باید همه‌ی تست‌ها پاس بشن. بعد:

```
python chess_bot_nn.py --mcts 200
```

با MCTS بازی کن (۲۰۰ شبیه‌سازی برای هر حرکت). برای مقایسه با v1:

```
python chess_bot_nn.py --mcts 200 --match 20
```

## MCTS تو نسخه‌ی وب (app.py)

**کل فایل app.py رو جایگزین نکن** — نسخه‌ی تو عمق ۴ و ۵ رو داره، نسخه‌ی اینجا قدیمی‌تره. فقط این سه تکه رو به app.py خودت اضافه کن:

**۱. بعد از تابع `load_bot`، این رو اضافه کن:**

```python
@st.cache_resource  # load the network once, not on every click
def load_mcts_player(model_changed_at, simulations):
    """Return a player function that uses MCTS, or None if no network."""
    if model_changed_at is None:
        return None
    try:
        from chess_bot_nn import make_mcts_player
        from value_net import load_model
        return make_mcts_player(load_model(MODEL_FILE), simulations)
    except Exception as error:
        st.warning(f"Could not load the network for MCTS ({error}).")
        return None
```

**۲. تو سایدبار، بعد از خط عمق (depth)، این رو اضافه کن:**

```python
    search = st.radio("Search", ["Minimax", "MCTS"], horizontal=True)
    simulations = 200
    if search == "MCTS":
        simulations = st.radio("MCTS simulations", [100, 200, 400],
                               index=1, horizontal=True)
```

**۳. خط حرکت ربات رو جایگزین کن:**

قبل:
```python
        move = chess_bot.choose_move(board.copy(), depth, evaluate_fn)
```

بعد:
```python
        if search == "MCTS":
            mcts_player = load_mcts_player(changed_at, simulations)
            if mcts_player is not None:
                move = mcts_player(board.copy())
            else:
                move = chess_bot.choose_move(board.copy(), depth, evaluate_fn)
        else:
            move = chess_bot.choose_move(board.copy(), depth, evaluate_fn)
```

## اگه بد شد چی؟

- مدل‌های جدید r5 به بعد جدا ذخیره می‌شن؛ `value_net.pt` فعلی (r4) با بکاپ r7 فرق داره — بکاپ r7 هنوز سر جاشه (`value_net_r7_backup.pt`) ولی فقط با معماری قدیمی (۱۲۸→۶۴) لود می‌شه.
- برای برگشتن به حالت قبل، فقط کافیه بدون `--label stockfish` آموزش بدی — رفتار قدیمی سر جاشه.
