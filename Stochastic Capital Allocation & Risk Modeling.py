import random as rd
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
simulations = 10000
rounds = 1000
winProb = 0.55
startingCash = 1000
netOdds = 1
bustThreshold = 1

def generateMarket(sims, rounds, win_prob):
    '''
    This  functions generates the market. It creates a 2-D array of size sims * rounds which are initialized randomly with values
    between 0 and 1. It then checks if the value is less than the win_prob, assigns 1 to that cell and -1 otherwise. Hence, we get
    an array of wins and losses. 
    '''
    draws = np.random.random((sims, rounds))
    return np.where(draws<win_prob, 1, -1)



def runSimulation(startCash, outcomes, fraction, thres):
    '''
    This function first creates growth factors. If it is a case of win, the wealth increases by factor of 1+f times (where f is 
    the fraction of  wealth in bet). In case of a loss, the wealth decreases to 1-f times of the initial wealth.
    Since we will be running multiple simulations, the amount of wealth used to bet will change. Hence, we compute the cumulative 
    product of wealth for each simulation across all the rounds. We multiply it with the startCash to get final results.
    '''
    multipliers = np.where(outcomes > 0, netOdds, 1)
    growthFactors = 1 + (outcomes * fraction * multipliers)

    wealth = startCash* np.cumulative_prod(growthFactors, axis=1)

    '''
    We will now implement the bust logic. If the wealth drops down below this bust threshold, all the values after it will be 
    discarded
    '''

    isBust = wealth < thres

    bustInd = np.maximum.accumulate(isBust, axis=1)

    wealth[bustInd] = 0

    return wealth


kellyFormula = (netOdds * winProb - (1-winProb))/netOdds

outComes = generateMarket(simulations, rounds, winProb)

kelly = runSimulation(startingCash, outComes, kellyFormula, 1)
partialKelly = runSimulation(startingCash, outComes, kellyFormula/2, 1)
fixedFraction = runSimulation(startingCash, outComes, 0.01, 1)
degenerate = runSimulation(startingCash, outComes, 0.5, 1)

results = {"Kelly": kelly, 'Partial kelly': partialKelly, 'Fixed fraction': fixedFraction, 'Degenerate': degenerate}


def maximumDrawdown(wealth):
    
    runMax = np.maximum.accumulate(wealth, axis=1)

    drawDowns = (wealth - runMax)/(runMax + 1e-9)

    return np.min(drawDowns, axis=1)


def sharpeRatio(wealth):
    # Returns = (price_today/price_yest) -1
    returns = (wealth[:, 1:]/(wealth[:,:-1]+ 1e-9))-1

    mu = np.mean(returns, axis=1)
    sigma = np.std(returns, axis=1)

    indiSharps = np.where(sigma>0, mu/sigma, 0)
    annualizedSharps = indiSharps*np.sqrt(252)


    return np.mean(annualizedSharps)

def getStats(wealth , startCash):

    finalWealth = wealth[:,-1]
    sharpe = sharpeRatio(wealth)
    metrics = {
        "Median Final Wealth": np.median(finalWealth),
        "Mean Final Wealth": np.mean(finalWealth),
        "Prob of Ruin (%)": np.mean(finalWealth == 0) * 100,
        "Prob of Profit (%)": np.mean(finalWealth > startCash) * 100,
        "Max Drawdown (Avg %)": np.mean(maximumDrawdown(wealth)) * 100,
        "Annualized Sharpe Ratio": sharpe
    }
    return metrics






def plot_results(results):
    plt.figure(figsize=(12, 8))
    
    for name, wealth in results.items():

        plt.plot(wealth[0], label=f"{name}")
        
    plt.yscale('log')
    plt.title("Wealth Evolution (Log Scale)")
    plt.xlabel("Rounds")
    plt.ylabel("Bankroll ($)")
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.show()


plot_results(results)



summary_data = []
for name, wealth in results.items():
    stats = getStats(wealth, startingCash)
    stats['Strategy'] = name
    summary_data.append(stats)

df = pd.DataFrame(summary_data).set_index('Strategy')
print(df.to_string()) 

import matplotlib.pyplot as plt

def plot_histograms(results):
    plt.figure(figsize=(12, 6))

    bins = np.logspace(0, 8, 100) 

    for name, wealth in results.items():

        final_wealth = wealth[:, -1]

        plt.hist(final_wealth[final_wealth > 0], bins=bins, alpha=0.5, label=name)

    plt.xscale('log')
    plt.xlabel("Final Bankroll ($) - Log Scale")
    plt.ylabel("Frequency (Number of Sims)")
    plt.title("Distribution of Final Wealth (10,000 Simulations)")
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.show()

plot_histograms(results)