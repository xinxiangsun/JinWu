"""GW-triggered instrument workflows. Network and search settings stay explicit."""


def search_gbm(
    event,
    *,
    root,
    template_root,
    output_root,
    skymap=True,
    interval=None,
    config=None,
    until=None,
    resume=None,
    **options,
):
    """Run the existing targeted search on measured data using this notice UTC."""
    if event.status != "active" or (skymap and not event.skymap_source):
        raise ValueError("active event and requested map required")

    from dataclasses import replace

    from jinwu.fermi.gbm.subthreshold import (
        GBMTargetedSearchConfig,
        GBMTargetedSearchInput,
        run_targeted_search,
    )

    settings = config or GBMTargetedSearchConfig()
    if interval is not None:
        settings = replace(settings, search_interval=interval)
    job = GBMTargetedSearchInput(
        target_id=event.superevent_id,
        trigger_time=event.event_time,
        root=root,
        template_root=template_root,
        output_root=output_root,
        skymap=event.skymap_source if skymap else None,
        **options,
    )
    return run_targeted_search(job, config=settings, until=until, resume=resume)
