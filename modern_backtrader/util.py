import exchange_calendars as xcals
from datetime import datetime

def get_exchange_calender_index(start: str | datetime, end: str | datetime):
    XSHG = xcals.get_calendar('XSHG')
    sessions = XSHG.sessions_in_range(start, end)
    return sessions