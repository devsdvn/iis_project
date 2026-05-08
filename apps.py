import streamlit as st
import json
import pandas as pd
import math
import requests
import os
from main import run_stock, run_portfolio, format_p1_report, format_p2_report

# Configure the Streamlit page
st.set_page_config(page_title="Investment Intelligence Dashboard", page_icon="💡", layout="wide")

st.title("💡 Investment Intelligence Dashboard")
st.markdown("Translating complex financial data into clear, actionable insights.")

# Sidebar Configuration
st.sidebar.header("Navigation")
mode = st.sidebar.radio("What would you like to analyze?", ["Single Company Analysis", "Overall Portfolio Health"])

if mode == "Single Company Analysis":
    st.header("Single Company Analysis")
    st.markdown("Understand what a company is truly worth and if it's safe to buy right now.")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        ticker = st.text_input("Enter Company Ticker (e.g., RELIANCE.NS, TCS.NS, AAPL)", value="TCS.NS")
    with col2:
        st.write("") # Spacer
        st.write("") # Spacer
        run_btn = st.button("Analyze Company", use_container_width=True, type="primary")

    if run_btn:
        with st.spinner(f"Gathering financial reports, running calculations, and asking AI to summarize {ticker}..."):
            try:
                analysis = run_stock(ticker)
                
                # --- EXECUTIVE SUMMARY ---
                st.subheader(f"Executive Summary: {ticker}")
                
                # Use colors to indicate the system's recommendation
                signal = analysis.get('signal', 'N/A')
                if signal == "STRONG_BUY":
                    st.success(f"**System Recommendation: STRONG BUY** - This stock looks like a great opportunity.")
                elif signal == "WATCHLIST":
                    st.info(f"**System Recommendation: WATCHLIST** - It has potential, but keep an eye on it before buying.")
                else:
                    st.error(f"**System Recommendation: REJECT / HOLD** - The risks currently outweigh the rewards.")
                
                # Show the AI Thesis right at the top for laymen
                st.markdown("#### The AI Analyst's Take:")
                st.info(analysis.get('narrative', 'Thesis generation unavailable.'))
# --- ELEVENLABS AUDIO INTEGRATION ---
                thesis_text = analysis.get('narrative', '')
                
                # Only show the listen button if a thesis actually generated
                if thesis_text and thesis_text != 'Thesis generation unavailable.':
                    if st.button("🔊 Listen to Thesis"):
                        api_key = os.getenv("ELEVENLABS_API_KEY")
                        
                        if not api_key:
                            st.error("⚠️ ElevenLabs API Key not found in .env file!")
                        else:
                            with st.spinner("Generating audio..."):
                                # We are using the voice ID for "Adam" - a great professional male voice
                                voice_id = "pNInz6obpgDQGcFmaJgB" 
                                url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
                                
                                headers = {
                                    "Accept": "audio/mpeg",
                                    "Content-Type": "application/json",
                                    "xi-api-key": api_key
                                }
                                
                                data = {
                                    "text": thesis_text,
                                    "model_id": "eleven_turbo_v2", # The turbo model is the fastest
                                    "voice_settings": {
                                        "stability": 0.5,
                                        "similarity_boost": 0.5
                                    }
                                }
                                
                                try:
                                    response = requests.post(url, json=data, headers=headers)
                                    if response.status_code == 200:
                                        # Streamlit natively plays the raw audio bytes!
                                        st.audio(response.content, format="audio/mp3")
                                    else:
                                        st.error(f"ElevenLabs Error: {response.json().get('detail', {})}")
                                except Exception as e:
                                    st.error(f"Failed to fetch audio: {e}")
                # ------------------------------------
                st.divider()

                # --- PLAIN ENGLISH METRICS ---
                st.subheader("Key Health Indicators")
                st.markdown("Hover over the **(?)** icon next to any number to see what it means in plain English.")
                
                m1, m2, m3, m4 = st.columns(4)
                
                # Valuation
                current = analysis.get('current_price', 0)
                fair_value = analysis.get('composite_iv', 0)
                mos = analysis.get('mos', 0) * 100
                
                m1.metric(
                    "Current Market Price", 
                    f"₹{current:.2f}",
                    help="What the stock is currently trading for on the open market."
                )
                m2.metric(
                    "True 'Fair' Value", 
                    f"₹{fair_value:.2f}", 
                    delta=f"{mos:.1f}% Discount" if mos > 0 else f"{mos:.1f}% Premium",
                    delta_color="normal" if mos > 0 else "inverse",
                    help="What our math says the company is ACTUALLY worth based on the cash it generates. If this is higher than the Current Price, it's a bargain!"
                )
                
                # Quality
                roic = analysis.get('roic', 0) * 100
                wacc = analysis.get('wacc', 0) * 100
                
                m3.metric(
                    "Return on Investment", 
                    f"{roic:.1f}%",
                    help="For every $100 the company invests into its own business, how much does it make back? Higher is better."
                )
                m4.metric(
                    "Cost of Borrowing Money", 
                    f"{wacc:.1f}%",
                    help="How much it costs the company to fund its operations (interest rates, etc.). The 'Return on Investment' MUST be higher than this number for the company to be healthy."
                )

                # --- VISUAL CHARTS ---
                st.divider()
                st.subheader("Data Visualized")
                
                chart_col1, chart_col2 = st.columns(2)
                
                with chart_col1:
                    st.markdown("**Valuation Reality Check**")
                    st.markdown("Is the market overpricing or underpricing this stock?")
                    val_df = pd.DataFrame({
                        "Metric": ["Current Market Price", "Pessimistic Value", "True Fair Value", "Optimistic Value"],
                        "Price": [current, analysis.get('iv_bear', 0), fair_value, analysis.get('iv_bull', 0)]
                    }).set_index("Metric")
                    st.bar_chart(val_df, color="#2E86C1")

                with chart_col2:
                    st.markdown("**Technical Trend (Last 14 Days)**")
                    st.markdown(f"**RSI Score: {analysis.get('rsi', 0):.1f}/100**")
                    if analysis.get('rsi', 0) > 70:
                        st.warning("The stock is 'Overbought' - It might be too hyped up right now. Wait for it to cool down.")
                    elif analysis.get('rsi', 0) < 30:
                        st.success("The stock is 'Oversold' - People might be panicking unnecessarily. Could be a buying opportunity.")
                    else:
                        st.info("The stock momentum is neutral.")

                # Keep the deep dive for the quants
                with st.expander("Show Raw Data & Geeky Details"):
                    st.json(analysis)
                    
            except Exception as e:
                st.error(f"An error occurred: {e}")

elif mode == "Overall Portfolio Health":
    st.header("Overall Portfolio Health")
    st.markdown("Upload your current holdings to see if your investments are balanced, risky, or optimized.")
    
    default_stub = '[{"ticker":"TCS.NS","shares":100,"avg_cost":3500.0,"current_price":3900.0,"weight":0.5,"market":"IN"}, {"ticker":"RELIANCE.NS","shares":150,"avg_cost":2500.0,"current_price":2900.0,"weight":0.5,"market":"IN"}]'
    stub_input = st.text_area("Paste your portfolio data here (JSON format):", value=default_stub, height=150)
    
    if st.button("Analyze My Portfolio", type="primary"):
        with st.spinner("Checking market trends, balancing risks, and writing your briefing..."):
            try:
                holdings = json.loads(stub_input)
                report = run_portfolio(live_mcp=False, stub_holdings=holdings)
                
                st.success("Portfolio Checkup Complete!")
                
                # --- AI BRIEFING ---
                st.subheader("Your Advisor's Briefing")
                st.info(report.get('briefing', 'No briefing available.'))
                
                st.divider()

                # --- PLAIN ENGLISH METRICS ---
                st.subheader("Portfolio Vitals")
                m1, m2, m3 = st.columns(3)
                rm = report.get('risk_metrics', {})
                
                m1.metric(
                    "Risk vs. Reward Score (Sharpe)", 
                    f"{rm.get('sharpe', 0):.2f}",
                    help="A score of 1.0 or higher is great. It means you are getting good returns without taking crazy risks."
                )
                m2.metric(
                    "Worst-Case Historical Drop", 
                    f"{rm.get('max_dd', 0)*100:.1f}%",
                    help="Historically, what is the largest percentage drop this portfolio has ever suffered from its peak?"
                )
                m3.metric(
                    "Market Volatility (Beta)", 
                    f"{rm.get('beta', 0):.2f}",
                    help="If this is 1.0, your portfolio moves exactly with the market. If it's 1.5, it's 50% more volatile than the market (higher highs, lower lows)."
                )

                st.divider()

                # --- CHARTS ---
                col_chart1, col_chart2 = st.columns(2)
                
                with col_chart1:
                    st.markdown("### Where is your money invested? (Sectors)")
                    sectors = report.get('attribution', {}).get('sector_weights', {})
                    if sectors:
                        sec_df = pd.DataFrame(list(sectors.items()), columns=["Sector", "Weight"]).set_index("Sector")
                        st.bar_chart(sec_df * 100) # Multiply by 100 to show as percentages

                with col_chart2:
                    st.markdown("### Recommended Action Plan")
                    trades = report.get('bl_result', {}).get('trade_list', [])
                    if trades:
                        st.markdown("To perfectly balance your risk, the AI suggests making these trades:")
                        # Clean up the trades table for laymen
                        clean_trades = []
                        for t in trades:
                            clean_trades.append({
                                "Company": t['ticker'],
                                "Action": t['action'],
                                "Shares to Trade": t['shares'],
                                "Value": f"₹{t['dollar_value']:,.0f}" if t['market'] == 'IN' else f"${t['dollar_value']:,.0f}"
                            })
                        st.dataframe(pd.DataFrame(clean_trades), use_container_width=True)
                    else:
                        st.success("Your portfolio is currently well-balanced! No trades are recommended at this time.")

                with st.expander("Show Advanced Quants & Math"):
                    st.code(format_p2_report(report), language="text")
                    
            except Exception as e:
                st.error(f"An error occurred: {e}")