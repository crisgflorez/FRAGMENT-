#!/usr/bin/env python
import pandas as pd
import readTob1
import pytz
import datetime
from datetime import datetime
from datetime import timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mticker
import numpy as np
from calendar import monthrange
import math

datalogger6=datalogger1.loc['2019-09-06 00:00:00':'2019-09-07 00:00:00']
datalogger17=datalogger1.loc['2019-09-17 00:00:00':'2019-09-18 00:00:00']