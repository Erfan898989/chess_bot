# My chess bot

## 1. Install and run

You need Python (3.10 to 3.13 is a safe choice). Unzip the folder, open a
terminal **inside it**, and run:

```bash
pip install python-chess torch numpy streamlit
```

If your computer says `pip` or `python` is not found, try `pip3` / `python3`.

| Command | What it does |
|---|---|
| `python chess_bot.py` | Play the basic bot by typing moves (`e2e4`, `quit`) |
| `python chess_bot.py --depth 2` | Same, but the bot looks further ahead |
| `python chess_bot.py --selfplay` | Watch the bot play itself once |
| `python chess_bot.py --train 100` | Learn from 100 self-play games |
| `python chess_bot.py --reset` | Forget what it learned |
| `python generate_data.py --games 300 --depth 1` | Make training data |
| `python train_value_net.py --epochs 20` | Train the neural network |
| `python chess_bot_nn.py` | Play the neural network bot |
| `python chess_bot_nn.py --selfplay` | Watch it play itself |
| `python chess_bot_nn.py --match 20` | Neural bot against the basic bot |
| `python chess_bot_nn.py --model value_net_r2.pt` | Use a particular weights file |
| `python train_loop.py --rounds 5 --games 200 --depth 2 --epochs 20` | Improve in rounds |
| `streamlit run app.py` | **Play on a visual board in your browser** |

`train_loop.py` with those numbers is slow and may run for hours. Try
`--rounds 1 --games 20` first to see how fast your computer is.

### Stockfish (optional)

Download it from stockfishchess.org, unzip it, and give the full path to the
program:

```bash
python train_loop.py --rounds 3 --games 200 --engine stockfish --movetime 50 --stockfish-path "C:\path\to\stockfish.exe"
```

## 2. How each part works

### chess_bot.py (the basic bot)
- **Evaluation:** adds up piece values (pawn 100 ... queen 900) plus a little
  extra for good squares, such as knights near the middle. A positive total
  means White is better.
- **Minimax:** "If I play this, what is the best reply for my opponent?"
  Depth 1 looks at its own move only. Depth 2 also looks at your reply.
- **Alpha-beta pruning:** once a move is clearly worse than one already found,
  the bot stops examining it. Same answer, less work.
- **Learning:** after a game someone wins, it picks 10 positions. Squares the
  winner's pieces stood on gain a point; the loser's squares lose a point.
  The totals are saved in `learned_weights.json`.
- **Randomness:** training games start with 4 random moves and 10% of later
  moves are random. Without this the bot would repeat very similar games.

Depth 1 is weak: it will grab a defended pawn with its queen because it never
looks at your answer. Use `--depth 2` for a better game.

### features.py (board to numbers)
A network only reads numbers. For each of the 12 kinds of piece there are 64
yes/no numbers ("is it on this square?"), plus one for whose turn it is.

### value_net.py (the network)
769 numbers go in, pass through layers of 128 and 64, and one number comes out
between 0 and 1: the estimated chance that White wins.

### generate_data.py (making examples)
Plays many games and saves every position with the final result
(1 White won, 0 Black won, 0.5 draw). Stored in `value_data.npz`.

### train_value_net.py (learning from examples)
The network guesses each result, measures its mistake (MSE loss), and adjusts
itself (the Adam method). One full pass over the data is an **epoch**. Every
10th game is held back to test it on positions it has not trained on.

How to read the output: if **loss** keeps falling while **validation accuracy**
stays flat, the network is memorizing games, not understanding chess. More
games is the cure.

### chess_bot_nn.py (version 2)
The same minimax search, with the network doing the scoring.

### train_loop.py (rounds)
Play games, train on all games so far, test the new network against the
previous one, repeat. Each round is saved as `value_net_r0.pt`,
`value_net_r1.pt`, ... and the newest is also copied to `value_net.pt`.
A new round is kept even if it lost its match, and 20 games is a small sample,
so compare versions with `chess_bot_nn.py --model ... --match 40`.

**Careful:** `generate_data.py` replaces `value_data.npz`, and
`train_value_net.py` starts a new network and replaces `value_net.pt`.
Run them to start over; use `train_loop.py` to continue.

### app.py (the web board)
Click a piece to see its legal moves (green), then click a square. Click the
piece again to cancel. Streamlit re-runs the file after every click, so the
game is kept in `st.session_state`. If `value_net.pt` exists you play the
neural bot, otherwise the basic bot. To go back to the basic bot, rename
`value_net.pt`.

## 3. Put it online (Streamlit Community Cloud)

1. Create a GitHub repository and upload all these files. Include
   `value_net.pt` if you want the online app to use your network.
2. Go to share.streamlit.io, sign in with GitHub, and create an app.
3. Choose your repository and set the main file to `app.py`.

`torch` is a large download, so the first build can take several minutes.

## 4. What limits this bot (honestly)

**Expect the neural bot to be weaker than the basic bot at first.** In a
practice run of 300 games, the trained network scored only 12% against the
basic bot. (That run used simplified stand-ins for the chess and torch
libraries, so your numbers will differ.) Why:

- The basic bot is *told* that a queen is worth 900. The network has to work
  that out from game results.
- It learns from games between weak players, with random moves mixed in, so
  who won often says little about whether a position was good.
- 300 games is tiny. The many positions from one game are nearly alike.
- The search stops in the middle of exchanges, so it misses recaptures.

Self-play rounds can help, but with this setup the most to hope for is a bit
better than the basic bot, and even that is not guaranteed. It will not be an
expert. The `--train` learning for the basic bot is also very crude: check it
helps, and use `--reset` if it plays worse.

What would make it really strong:

1. **Better data:** millions of positions from master games, or positions
   scored by Stockfish. (The `--engine stockfish` option here only records who
   won, which is much less informative than Stockfish's score for each
   position.)
2. **Many more games:** hundreds of thousands or more.
3. **A bigger network**, ideally one that understands the board's shape
   (a convolutional or residual network).
4. **MCTS plus a policy network:** the AlphaZero method. A second output
   suggests which moves are worth searching.
5. **A GPU** to train the bigger network and play games far faster. This code
   runs on the CPU only.
6. **A cheap first upgrade:** "quiescence search", which keeps looking while
   captures are still happening.
