# multi-agent-system-with-ollama.py
# pip install crewai yfinance newsapi-python pandas matplotlib

import os
import sys
from datetime import date

import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from crewai import Agent, Task, Crew, LLM

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


# =========================
# Configuration des clés
# =========================
NEWS_API_KEY = os.getenv("NEWS_API_KEY")  # optionnel (NewsAPI)
HF_TOKEN = os.getenv("HF_TOKEN")  # optionnel (Hugging Face), non utilisé par défaut

# LLM via Ollama (API OpenAI-compatible)
# Ollama expose une API compatible OpenAI sur /v1
ollama_host = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
crew_llm = LLM(
    model=os.getenv("LLM_MODEL", "llama3.1:8b"),
    base_url=f"{ollama_host}/v1",
    api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
)



# =========================
# Outils financiers
# =========================
class FinanceTools:
    """Helper pour récupérer les prix, les news et générer des graphiques."""

    def __init__(self, news_api_key=None):
        self.news_api_key = news_api_key or NEWS_API_KEY

        try:
            from newsapi import NewsApiClient
            if self.news_api_key:
                self.newsapi = NewsApiClient(api_key=self.news_api_key)
            else:
                self.newsapi = None
        except Exception:
            self.newsapi = None
            print("Warning: newsapi-python non disponible ou NEWS_API_KEY manquante.")

    def stock_prices(self, ticker: str, period: str = "1mo", interval: str = "1d") -> pd.DataFrame:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval=interval)
        return df.reset_index()

    def last_stock_price(self, ticker: str) -> dict:
        df = self.stock_prices(ticker, period="5d", interval="1d")
        if df.empty:
            return {}

        last = df.iloc[-1].to_dict()
        return {
            "date": str(last.get("Date", last.get("date", ""))),
            "open": float(last.get("Open", last.get("open", 0))),
            "close": float(last.get("Close", last.get("close", 0))),
            "high": float(last.get("High", last.get("high", 0))),
            "low": float(last.get("Low", last.get("low", 0))),
            "volume": int(last.get("Volume", last.get("volume", 0))),
        }

    def search_news(self, ticker_or_query: str, num_articles: int = 5,
                    from_datetime: str = None, to_datetime: str = None) -> str:
        if not self.newsapi:
            return (
                f"[newsapi indisponible] Impossible de récupérer les news pour {ticker_or_query}. "
                f"Définissez NEWS_API_KEY et installez newsapi-python."
            )

        to_dt = to_datetime or date.today().isoformat()
        from_dt = from_datetime or date.today().isoformat()

        try:
            all_articles = self.newsapi.get_everything(
                q=ticker_or_query,
                from_param=from_dt,
                to=to_dt,
                language="en",
                sort_by="relevancy",
                page_size=num_articles,
            )
        except Exception as e:
            return f"Erreur lors de la récupération des news: {e}"

        articles = all_articles.get("articles", [])
        if not articles:
            return f"Aucune news récente trouvée pour {ticker_or_query}."

        news_concat = []
        for a in articles:
            title = a.get("title", "")
            desc = a.get("description", "")
            content = a.get("content", "")
            snippet = (content or "")[:300]
            news_concat.append(f"{title} — {desc or ''} — {snippet}")

        return "\n\n".join(news_concat)

    def plot_stock_price(self, ticker: str, list_column=None, save_path: str = None):
        if list_column is None:
            list_column = ["Close", "Volume"]

        df = self.stock_prices(ticker, period="1mo", interval="1d")
        if df.empty:
            raise ValueError(f"Aucune donnée de prix pour {ticker}")

        if "Date" not in df.columns:
            raise ValueError("La colonne Date est absente du dataframe.")

        df_plot = df.set_index("Date")
        available = [c for c in list_column if c in df_plot.columns]

        if not available:
            raise ValueError(f"Aucune colonne disponible parmi: {list_column}")

        ax = df_plot[available].plot(title=f"{ticker} - Last 30 days")
        ax.set_xlabel("Date")
        ax.set_ylabel("Value")

        fig = ax.get_figure()
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path)
            plt.close(fig)
            return save_path

        plt.show()
        return "plotted"


finance_tool = FinanceTools(news_api_key=NEWS_API_KEY)


# =========================
# Agents
# =========================
market_researcher = Agent(
    role="Market Researcher",
    goal=(
        "Produce a concise, data-driven market summary focusing on price action, recent volatility, "
        "and key technical statistics for {ticker}. Include moving averages, percent change, and notable dates."
    ),
    backstory=(
        "You are a quantitative market researcher. You receive raw price data and your job is to compute "
        "and explain key statistics succinctly for traders and analysts."
    ),
    llm=crew_llm,
    allow_delegation=False,
    verbose=True,
)

news_analyst = Agent(
    role="News Analyst",
    goal=(
        "Summarize the latest news for {ticker} and extract: 1) Top 3 headlines, 2) Key impacts "
        "(business, regulatory, macro), and 3) a short sentiment label with brief justification."
    ),
    backstory=(
        "You synthesize raw news text about a company or ticker and produce a high-signal summary useful for investors."
    ),
    llm=crew_llm,
    allow_delegation=False,
    verbose=True,
)

report_writer = Agent(
    role="Investment Report Writer",
    goal=(
        "Create an executive summary for {ticker} combining market research and news analysis. "
        "Include an investment thesis, key risks, and recommended watchlist triggers."
    ),
    backstory=(
        "You are an investment report writer who must produce a short, balanced note for portfolio managers. "
        "Explicitly separate facts from opinions."
    ),
    llm=crew_llm,
    allow_delegation=False,
    verbose=True,
)

chart_assistant = Agent(
    role="Charting Assistant",
    goal=(
        "Recommend and describe 1-2 charts to visualize the most important price and volume moves for {ticker}, "
        "and provide plotting parameters."
    ),
    backstory=(
        "You recommend concise visualizations traders care about: close price, moving averages, volume bars, return distribution."
    ),
    llm=crew_llm,
    allow_delegation=False,
    verbose=True,
)


# =========================
# Tasks
# =========================
plan_task = Task(
    description=(
        "Given the inputs (ticker, price_summary, last_price, news), produce the specific outputs required by your role. "
        "Return results in plain text and include a short 'OUTPUT_TYPE' header."
    ),
    expected_output="A structured text response tailored to the agent role, with clear OUTPUT_TYPE tags.",
    agent=market_researcher,
)

news_task = Task(
    description=(
        "Analyze the provided news text and produce the top headlines, impacts and sentiment labels. "
        "Use 'OUTPUT_TYPE: NEWS_SUMMARY'."
    ),
    expected_output="Top 3 headlines and sentiment.",
    agent=news_analyst,
)

write_task = Task(
    description=(
        "Using outputs from the Market Researcher and News Analyst, write an executive summary with an investment thesis, risks, "
        "and watchlist triggers. Tag with 'OUTPUT_TYPE: REPORT'."
    ),
    expected_output="A short investment memo in markdown, 3 watchlist triggers.",
    agent=report_writer,
)

chart_task = Task(
    description="Recommend plot parameters and windows. Tag with 'OUTPUT_TYPE: PLOT_INSTRUCTIONS'.",
    expected_output="Exact plotting instructions describing dataframe columns and any moving average windows.",
    agent=chart_assistant,
)


crew = Crew(
    agents=[market_researcher, news_analyst, report_writer, chart_assistant],
    tasks=[plan_task, news_task, write_task, chart_task],
    verbose=False,
)


# =========================
# Pipeline
# =========================
def run_finance_pipeline(ticker: str, num_news: int = 5, show_plot: bool = True, save_plot_path: str = None):
    print(f"Fetching prices for {ticker} ...")
    prices_df = finance_tool.stock_prices(ticker, period="1mo", interval="1d")
    last_price = finance_tool.last_stock_price(ticker)

    if not prices_df.empty and "Close" in prices_df.columns:
        prices_df["pct_change"] = prices_df["Close"].pct_change() * 100
        mean_pct = prices_df["pct_change"].mean()
        std_pct = prices_df["pct_change"].std()
        latest_close = float(prices_df["Close"].iloc[-1])

        price_summary = (
            f"Rows: {len(prices_df)}\n"
            f"Latest close: {latest_close:.2f}\n"
            f"Mean daily % change (period): {mean_pct:.3f}\n"
            f"Std daily % change (period): {std_pct:.3f}\n"
            f"Recent closes (last 5): {list(prices_df['Close'].tail(5).round(2))}\n"
        )
    else:
        price_summary = "No price data available."

    print(f"Fetching news for {ticker} ...")
    news_text = finance_tool.search_news(ticker, num_articles=num_news)

    inputs = {
        "ticker": ticker,
        "price_summary": price_summary,
        "last_price": last_price,
        "news": news_text,
        "prices_head": prices_df.head(10).to_csv(index=False) if not prices_df.empty else "",
    }

    print("Starting Crew multi-agent analysis...")
    try:
        result = crew.kickoff(inputs=inputs)
    except Exception as e:
        print(f"Crew execution failed: {e}")
        print("Skipping Crew LLM analysis. Returning raw finance data.")
        return {
            "price_summary": price_summary,
            "news": news_text,
            "last_price": last_price,
            "prices_head": prices_df.head(10).to_csv(index=False) if not prices_df.empty else "",
            "crew_error": str(e),
        }

    try:
        tasks_output = result.dict().get("tasks_output", result)
    except Exception:
        tasks_output = result

    print("=== CREW OUTPUT ===")
    print(tasks_output)

    if show_plot:
        try:
            finance_tool.plot_stock_price(ticker, list_column=["Close", "Volume"], save_path=save_plot_path)
            if save_plot_path:
                print(f"Saved plot to {save_plot_path}")
        except Exception as e:
            print("Plotting failed:", e)

    return tasks_output


if __name__ == "__main__":
    ticker = "NVDA"
    outputs = run_finance_pipeline(ticker, num_news=5, show_plot=False)

    if isinstance(outputs, dict):
        for k, v in outputs.items():
            print(f"\n-- {k} --\n{v}\n")
    else:
        print(outputs)