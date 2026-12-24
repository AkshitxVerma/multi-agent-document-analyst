# Production Incident Response Runbook

Owner: Site Reliability Engineering. Version 6.0, last reviewed 10 August 2026.

## Severity levels

- SEV1: complete outage of a customer-facing system (for example shipment tracking or booking) or confirmed data breach. Acknowledge within 5 minutes; status page update within 15 minutes; executive notification within 30 minutes.
- SEV2: major degradation, such as more than 5% of booking requests failing, or a key feature unavailable for a subset of customers. Acknowledge within 15 minutes; status page update within 30 minutes.
- SEV3: minor degradation with a workaround available. Acknowledge within 4 business hours.
- SEV4: cosmetic issues or internal tooling problems. Handled through the normal backlog.

## Roles

Every SEV1 and SEV2 incident has an Incident Commander (IC), a Communications Lead and an Operations Lead. The on-call SRE is the IC until they hand over explicitly. The IC owns decisions; the Communications Lead owns the status page and stakeholder updates.

## Declaring an incident

Declare an incident with the /incident command in Slack, which creates a dedicated channel and a Pagerline page to the on-call rotation. Anyone can declare an incident; it is always better to declare and downgrade than to wait.

## During the incident

Updates must be posted in the incident channel every 30 minutes for SEV1 and every 60 minutes for SEV2. Prefer rollback over forward fixes when a recent deploy is the suspected cause. Production changes during a SEV1 require approval from the IC.

## Security incidents

If an incident involves suspected unauthorised access or data exposure, page the Security Operations Center (SOC) immediately and treat it as SEV1 until the SOC downgrades it.

## Postmortems

A blameless postmortem is required for every SEV1 and SEV2 incident. The draft is due within 5 business days of resolution, and action items must have an owner and a due date. Postmortems are reviewed in the weekly reliability review on Wednesdays.
