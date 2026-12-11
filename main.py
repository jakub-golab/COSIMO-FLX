import new_variables
import pandas as pd
import numpy as np
from functools import lru_cache
from pathlib import Path
from dataclasses import dataclass


def input_and_parameters():

    data_path = Path.cwd().joinpath("COSIMO_input_data")
    results_path = Path.cwd().joinpath("results")
    sex_dict = {"male": 0, "female": 1}

    sex = input("Please enter desired sex (male / female):\n").lower()
    while sex not in sex_dict.keys():
        sex = input("Invalid input. Please try again:\n").lower()
    sex = sex_dict.get(sex)

    sensitivity_analyses = input("Conduct sensitivity analyses? If yes which one? (no / lower / higher):\n").lower()
    while sensitivity_analyses not in ["no", "lower", "higher"]:
            sensitivity_analyses = input("Invalid input. Please try again:\n").lower()

    return data_path, results_path, sex, sensitivity_analyses


@lru_cache(maxsize=None)
def choose_dataset(sensitivity_analyses, sex, data_path):

    options = {("no", 0): data_path.joinpath("COSIMO_input_males.csv"),
               ("no", 1): data_path.joinpath("COSIMO_input_females.csv"),
               ("lower", 0): data_path.joinpath("COSIMO_input_males_lower.csv"),
               ("lower", 1): data_path.joinpath("COSIMO_input_females_lower.csv"),
               ("higher", 0): data_path.joinpath("COSIMO_input_males_upper.csv"),
               ("higher", 1): data_path.joinpath("COSIMO_input_females_upper.csv")
               }

    data = pd.read_csv(options.get((sensitivity_analyses, sex)), sep=';')
    data["new_c"] = new_variables.new_c(data, verbose=False)
    return data


def crc_mortality(sex):                                   # years 1-10 after sreening or symptomatic detection
    mort_screening_women = np.array([0.03693508, 0.019199522, 0.013314737, 0.008576257, 0.00598139, 0.003085637, 0.003135406, 0.003186806, 0, 0])
    mort_screening_men = np.array([0.046467561, 0.022037461, 0.02065225, 0.014965398, 0.011914759, 0.00832752, 0.004302552, 0.004375477, 0.004450916, 0])

    mort_symptomatic_women = np.array([0.20634123, 0.107259899, 0.074384005, 0.04791205, 0.033415584, 0.017238198, 0.017516233, 0.017803385, 0, 0])
    mort_symptomatic_men = np.array([0.196896447, 0.093379074, 0.087509532, 0.063412704, 0.050486268, 0.035286102, 0.018231152, 0.018540155, 0.018859813, 0])

    if sex == 0:
        return mort_screening_men, mort_symptomatic_men
    
    return mort_screening_women, mort_symptomatic_women


def initial_state(sensitivity_analyses, sex):

    options = {("no", 0): np.array([0.715250625, 0, 0.217416645, 0, 0.062503267, 0, 0.004829463] + [0] * 25),
               ("no", 1): np.array([0.831897819, 0, 0.131524491, 0, 0.033931444, 0, 0.002646246] + [0] * 25),
               ("lower", 0): np.array([0.717148379, 0, 0.216648952, 0, 0.061714242, 0, 0.004488427] + [0] * 25),
               ("lower", 1): np.array([0.833712325, 0, 0.130537481, 0, 0.033310830, 0, 0.002439363] + [0] * 25),
               ("higher", 0): np.array([0.713241662, 0, 0.218254941, 0, 0.063378867, 0, 0.005124531] + [0] * 25),
               ("higher", 1): np.array([0.830091495, 0, 0.132490528, 0, 0.034563632, 0, 0.002854346] + [0] * 25)
    }

    return options.get((sensitivity_analyses, sex))


# function defining a set of 55 time-depending transition matrices age 45 to 100 
# 32 states
STATES = (
    ["nothing", "dia_nothing", "nonadv", "dia_nonadv",
     "adv", "dia_adv", "preclin", "dia_preclin"]
    + [f"clin_scr_y{k}" for k in range(1, 11)]
    + [f"clin_sym_y{k}" for k in range(1, 11)]
    + ["crc_death", "crc_death_preclin", "non_crc_death", "survivor"]
)
IDX = {name: i for i, name in enumerate(STATES)}
N_STATES = len(STATES)  
N_TRANSIENT = 28        # states 0-27
 
 
def transition_matrices_45_to_100(data, mort_scr, mort_sym,
                                  SE_nonadv=0.0, SE_dia_nonadv=0.0,
                                  SE_adv=0.0, SE_dia_adv=0.0,
                                  SE_preclin=0.0, SE_dia_preclin=0.0,
                                  SP=1.0, SP_dia=1.0):
 
    # age-dependent vectors (from the CSV file)
    a = data["tr_no_nonadv"].to_numpy(dtype=float)            # p_no_nonadv
    b = data["tr_nonadv_adv"].to_numpy(dtype=float)           # p_nonadv_adv
    # c = data["tr_adv_preclin"].to_numpy(dtype=float)          # p_adv_preclin
    c = data["new_c"].to_numpy(dtype=float)
    pc = data["tr_preclin_clin"].to_numpy(dtype=float)        # p_preclin_clin
    pd_ = data["tr_preclin_crc_death"].to_numpy(dtype=float)  # p_preclin_crc_death
    d = data["p_agedeath_1012_input"].to_numpy(dtype=float)   # p_agedeath_1012
 
    n = len(a)         
    s = 1 - d           
 
    M = np.zeros((n, N_STATES, N_STATES))
 
    def put(frm, to, p):
        M[:, IDX[frm], IDX[to]] = p
 
    # absorbing states
    for k in range(N_TRANSIENT, N_STATES):
        M[:, k, k] = 1.0
 
    # nothing
    put("nothing", "nothing",     SP * (1 - a) * s)
    put("nothing", "dia_nothing", (1 - SP) * (1 - a) * s + SE_nonadv * a * s)
    put("nothing", "nonadv",      (1 - SE_nonadv) * a * s)
 
    # dia_nothing
    put("dia_nothing", "dia_nothing",
        SP_dia * (1 - a) * s + (1 - SP_dia) * (1 - a) * s + SE_dia_nonadv * a * s)
    put("dia_nothing", "dia_nonadv", (1 - SE_dia_nonadv) * a * s)
 
    # nonadv
    put("nonadv", "dia_nothing", SE_nonadv * s)   # = SE*b*s + SE*(1-b)*s
    put("nonadv", "nonadv",      (1 - SE_nonadv) * (1 - b) * s)
    put("nonadv", "adv",         (1 - SE_nonadv) * b * s)
 
    # dia_nonadv
    put("dia_nonadv", "dia_nothing", SE_dia_nonadv * s)
    put("dia_nonadv", "dia_nonadv",  (1 - SE_dia_nonadv) * (1 - b) * s)
    put("dia_nonadv", "dia_adv",     (1 - SE_dia_nonadv) * b * s)
 
    # adv
    put("adv", "dia_nothing", SE_adv * s)
    put("adv", "adv",         (1 - SE_adv) * (1 - c) * s)
    put("adv", "preclin",     (1 - SE_adv) * c * s)
 
    # dia_adv
    put("dia_adv", "dia_nothing", SE_dia_adv * s)
    put("dia_adv", "dia_adv",     (1 - SE_dia_adv) * (1 - c) * s)
    put("dia_adv", "dia_preclin", (1 - SE_dia_adv) * c * s)
 
    # preclin i dia_preclin
    for frm, SE in (("preclin", SE_preclin), ("dia_preclin", SE_dia_preclin)):
        alive = (1 - pd_) * s
        put(frm, "clin_scr_y1", SE * alive)                    # detected during screening
        put(frm, "clin_sym_y1", (1 - SE) * pc * alive)         # detected by symptoms
        put(frm, frm,           (1 - SE) * (1 - pc) * alive)   # stays in preclin
        put(frm, "crc_death_preclin", pd_ * s)
 
    # tunnel states
    for prefix, mort in (("clin_scr", mort_scr), ("clin_sym", mort_sym)):
        for k in range(1, 11):
            nxt = f"{prefix}_y{k + 1}" if k < 10 else "survivor"
            put(f"{prefix}_y{k}", "crc_death", mort[k - 1] * s)
            put(f"{prefix}_y{k}", nxt,         (1 - mort[k - 1]) * s)
 
    # death from other causes
    M[:, :N_TRANSIENT, IDX["non_crc_death"]] = d[:, None]
 
    # controm: every row in a matrix must sum to 1
    assert np.allclose(M.sum(axis=2), 1.0), "Rows of the matrix doens't sum up to 1"
 
    return M


COLUMN_NAMES = (
    ["nothing", "dia_nothing", "non_advanced", "dia_non_advanced",
     "advanced", "dia_advanced", "preclinical", "dia_preclinical"]
    + [f"clin_scr_y{k}" for k in range(1, 11)]
    + [f"clin_sym_y{k}" for k in range(1, 11)]
    + ["crc_death", "crc_death_preclin", "non_crc_death", "survivor"]
)
 
def markov_chain(initial_state, M, start_age, end_age):
    first = start_age - 45           
    n_cycles = end_age - start_age
 
    if n_cycles < 1:
        raise ValueError("end_age must be greater than start_age")
    if first < 0 or first + n_cycles > len(M):
        raise ValueError(f"Age out of range: please enter age between 45-{44 + len(M)}")
 
    prevalences = np.empty((n_cycles, M.shape[1]))
    state = np.asarray(initial_state, dtype=float)
 
    for i in range(n_cycles):
        state = state @ M[first + i]
        prevalences[i] = state
 
    return prevalences
 
 
def all_cum_prev(prevalences, nsim):
    return pd.DataFrame(prevalences * nsim, columns=COLUMN_NAMES)


# Screening

@dataclass(frozen=True)
class ScreeningTest:
    SE_nonadv: float    # sensitivity: non-advanced adenomas (per person)
    SE_adv: float       # sensitivity: advanced adenomas (per person)
    SE_preclin: float   # sensitivity: preclinical cancer
    SP: float           # specificity


COLONOSCOPY = ScreeningTest(SE_nonadv=0.70, SE_adv=0.90, SE_preclin=0.95, SP=0.86)


def ask_int(prompt, min_value, max_value=None):
    while True:
        try:
            value = int(input(prompt))
        except ValueError:
            print("Invalid input. Please enter a whole number.")
            continue
        if value < min_value or (max_value is not None and value > max_value):
            if max_value is None:
                print(f"Value must be {min_value} or more.")
            else:
                print(f"Value must be between {min_value} and {max_value}.")
            continue
        return value


def screening_input(first_age, last_age):
    start = ask_int("Age of the first colonoscopy:\n", first_age, last_age)
    end = ask_int("Age of the last colonoscopy:\n", start, last_age)
    interval = ask_int("Interval between colonoscopies (years):\n", 1)

    return start, end, interval


def screening_parameters(n_ages, schedule, first_age=45):
    p = {k: np.zeros(n_ages) for k in
         ("SE_nonadv", "SE_dia_nonadv", "SE_adv", "SE_dia_adv", "SE_preclin", "SE_dia_preclin")}
    p["SP"] = np.ones(n_ages)
    p["SP_dia"] = np.ones(n_ages)

    for age, test in schedule.items():
        i = age - first_age
        if not 0 <= i < n_ages:
            raise ValueError(f"Age {age} out of range {first_age}-{first_age + n_ages - 1}")
        # the same sensitivity for the "dia_" states - change here if it should differ
        p["SE_nonadv"][i] = p["SE_dia_nonadv"][i] = test.SE_nonadv
        p["SE_adv"][i] = p["SE_dia_adv"][i] = test.SE_adv
        p["SE_preclin"][i] = p["SE_dia_preclin"][i] = test.SE_preclin
        p["SP"][i] = p["SP_dia"][i] = test.SP
    return p


def crc_deaths(results):
    last = results.iloc[-1]
    return last["crc_death"] + last["crc_death_preclin"]


def main():
    START_AGE, END_AGE = 45, 100
    NSIM = 100_000

    data_path, results_path, sex, sensitivity_analyses = input_and_parameters()
    data = choose_dataset(sensitivity_analyses, sex, data_path)
    mort_scr, mort_sym = crc_mortality(sex)
    init = initial_state(sensitivity_analyses, sex)

    # the chain runs for ages 45..99 (transition from age a to a+1), so the last age at which a colonoscopy can still have an effect is END_AGE - 1
    start, end, interval = screening_input(first_age=START_AGE, last_age=END_AGE - 1)
    schedule = {age: COLONOSCOPY for age in range(start, end + 1, interval)}
    print(f"\nColonoscopy at ages: {', '.join(map(str, schedule))}")

    scr = screening_parameters(len(data), schedule, first_age=START_AGE)
    M = transition_matrices_45_to_100(data, mort_scr, mort_sym, **scr)
    prev = markov_chain(init, M, start_age=START_AGE, end_age=END_AGE)
    results = all_cum_prev(prev, nsim=NSIM)

    # reference scenario: no screening
    M0 = transition_matrices_45_to_100(data, mort_scr, mort_sym)
    results0 = all_cum_prev(markov_chain(init, M0, START_AGE, END_AGE), nsim=NSIM)

    results_path.mkdir(exist_ok=True)
    results.to_csv(results_path / "results.csv", sep=";", index=False)
    results0.to_csv(results_path / "results_no_screening.csv", sep=";", index=False)

    d0, d1 = crc_deaths(results0), crc_deaths(results)
    print(f"CRC deaths per {NSIM:,} people: no screening {d0:.0f}, "
          f"with colonoscopy {d1:.0f} ({(d0 - d1) / d0:.1%} reduction)")

    return 0


if __name__ == "__main__":
    main()
