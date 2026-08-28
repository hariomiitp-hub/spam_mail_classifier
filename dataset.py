"""
dataset.py
----------
Generates a labeled corpus of spam / ham (legitimate) emails.

The synthetic corpus keeps this demo self-contained and runnable offline. In
real-world use, replace build_dataset() with a loader for a real corpus.
"""

import random

random.seed(42)

SPAM_OPENERS = [
    "CONGRATULATIONS!!!", "URGENT NOTICE", "Dear Winner", "ATTENTION",
    "FINAL NOTICE", "Hello Valued Customer", "Dear Beneficiary",
    "You have been selected", "GREAT NEWS", "Act now",
]

SPAM_BODIES = [
    "You have WON a ${amount} prize in our international lottery! To claim your winnings, "
    "click the link below and enter your bank details immediately.",
    "Your account will be SUSPENDED unless you verify your password within 24 hours. "
    "Click here to confirm your identity now: {link}",
    "Make ${amount} per week working from home! No experience needed. Limited spots available, "
    "sign up now before it's too late!",
    "Hot singles in your area want to meet you tonight! Click here for FREE access, no credit "
    "card required!!!",
    "Buy cheap VIAGRA and CIALIS online, no prescription needed, discreet shipping worldwide. "
    "Order now and save 80%!",
    "You are pre-approved for a ${amount} loan with 0% interest! Apply now, no credit check, "
    "instant approval guaranteed.",
    "Free iPhone! You have been randomly chosen to receive a free iPhone 17. "
    "Claim your prize before the offer expires!",
    "Investment opportunity of a lifetime! Turn ${amount} into millions with our secret crypto "
    "trading algorithm. Limited time offer, act fast!",
    "Your PayPal account has unusual activity. Verify your account now to avoid permanent "
    "suspension: {link}",
    "Weight loss miracle pill! Lose 20 pounds in 10 days GUARANTEED, doctors hate this one "
    "trick, order now with free shipping.",
    "Nigerian prince here, I need your help transferring ${amount} out of the country, "
    "you will receive 30% commission, reply urgently.",
    "Get rich quick with this one weird trick! Financial advisors don't want you to know this "
    "secret, click now to learn more.",
    "Refinance your mortgage today and save thousands! Rates have never been lower, apply "
    "now for a free no-obligation quote.",
    "Your package could not be delivered. Click here to reschedule delivery and pay a small "
    "redelivery fee: {link}",
    "Exclusive offer just for you! Buy one get TWO free, this deal expires in 1 hour, "
    "click now before stock runs out!!!",
]

SPAM_CLOSERS = [
    "Click here now: {link}", "Reply immediately to claim your reward.",
    "This offer expires in 24 hours, act now!", "Limited time only, don't miss out!!!",
    "Unsubscribe is not available, this is a one-time notice.",
    "100% risk free, satisfaction guaranteed or your money back!",
    "Call now: 1-800-555-{num}", "Visit {link} to complete your claim.",
]

HAM_OPENERS = [
    "Hi team,", "Hey,", "Good morning,", "Hi John,", "Dear Professor Sharma,",
    "Hello everyone,", "Hi Priya,", "Dear Sir/Madam,", "Hi all,", "Hey there,",
]

HAM_BODIES = [
    "Just wanted to follow up on the meeting we had yesterday. Can you send over the updated "
    "project timeline when you get a chance?",
    "Attached is the report you requested. Let me know if you need any changes before "
    "Friday's presentation.",
    "Thanks for your help with the assignment submission. I really appreciate you taking the "
    "time to review my draft.",
    "Reminder: the lab session has been rescheduled to 3 PM tomorrow in room 204. Please bring "
    "your laptops.",
    "Can we push our call to next week? Something urgent came up on my end and I need a "
    "couple more days to finish the analysis.",
    "The quarterly numbers look good overall, revenue is up 8% compared to last quarter. "
    "Let's discuss the details in our sync on Monday.",
    "Here are my notes from the seminar on machine learning applications in agriculture. "
    "I found the section on yield prediction particularly relevant to our project.",
    "Please find attached the invoice for last month's services. Let me know if you have any "
    "questions about the billing.",
    "Congratulations on the paper acceptance! The committee was impressed with the "
    "methodology section, well done to the whole team.",
    "Could you review the code changes in the pull request when you have a moment? I want to "
    "merge it before the end of the sprint.",
    "Just checking in to see how the internship application is going. Let me know if you need "
    "a recommendation letter.",
    "The venue for the workshop has been confirmed. It will be held in the main auditorium "
    "starting at 10 AM sharp.",
    "I've scheduled our weekly one-on-one for Thursday at 2 PM, let me know if that time "
    "doesn't work for you.",
    "Thanks for sending the dataset. I'll start the exploratory analysis today and share "
    "results by end of week.",
    "Reminder that the fee payment deadline is next Monday. You can pay online through the "
    "student portal.",
]

HAM_CLOSERS = [
    "Best regards,\n{name}", "Thanks,\n{name}", "See you then,\n{name}",
    "Let me know if you have questions.\n{name}", "Talk soon,\n{name}",
    "Cheers,\n{name}", "Regards,\n{name}",
]

NAMES = ["Alex", "Priya", "Rahul", "Sarah", "Prof. Mehta", "David", "Ananya", "Team Lead"]
LINKS = [
    "http://claim-your-prize.example-secure.com",
    "http://verify-account.example-login.net",
    "http://bit.ly/free-cash-now",
    "http://secure-update.example.biz",
]


def _fill(template: str) -> str:
    return template.format(
        amount=random.choice([500, 1000, 5000, 10000, 25000, 100000]),
        link=random.choice(LINKS),
        num=random.randint(1000, 9999),
        name=random.choice(NAMES),
    )


def _make_spam() -> str:
    return " ".join([
        random.choice(SPAM_OPENERS),
        _fill(random.choice(SPAM_BODIES)),
        _fill(random.choice(SPAM_CLOSERS)),
    ])


def _make_ham() -> str:
    return "\n\n".join([
        random.choice(HAM_OPENERS),
        random.choice(HAM_BODIES),
        _fill(random.choice(HAM_CLOSERS)),
    ])


def build_dataset(n_spam: int = 350, n_ham: int = 350):
    """Return (texts, labels), where label 1 means spam and 0 means ham."""
    texts, labels = [], []
    for _ in range(n_spam):
        texts.append(_make_spam())
        labels.append(1)
    for _ in range(n_ham):
        texts.append(_make_ham())
        labels.append(0)

    combined = list(zip(texts, labels))
    random.shuffle(combined)
    texts, labels = zip(*combined)
    return list(texts), list(labels)


if __name__ == "__main__":
    texts, labels = build_dataset(5, 5)
    for text, label in zip(texts, labels):
        print(f"--- label={label} ---")
        print(text)
        print()
